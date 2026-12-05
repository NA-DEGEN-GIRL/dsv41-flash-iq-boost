from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from dsv41_iq import (
    DSV41_ASST_ID,
    DSV41_DSML_ID,
    DSV41_THINK_CLOSE_ID,
    DSV41_THINK_OPEN_ID,
    SOFT_LAND_WARN_TEXT,
    AnswerLoopGuard,
    ConfTracker,
    OverthinkLoopGuard,
    PhaseSplitState,
    SoftLandGate,
    adaptive_reserve_for,
    apply_top_nsigma_logits,
    boundary_sets_for_tokenizer,
    extract_consensus_key,
    non_alpha_ids_for_tokenizer,
    select_deepconf_winner,
    should_prune_straggler,
    strip_internal_think_cues,
)
from dsv41_iq.integrations import DSV41IQLogitsProcessor


def test_soft_land_gate_zero_touch_on_natural_close():
    gate = SoftLandGate(
        max_tokens=4096,
        reserve=1024,
        close=[10, DSV41_THINK_CLOSE_ID, 10],
        close_after_nl=[DSV41_THINK_CLOSE_ID, 10],
        boundary_ids=frozenset({10, 99}),
        nl_ids=frozenset({10}),
        ends=(1,),
    )
    natural = [50] * 120 + [DSV41_THINK_CLOSE_ID] + [60] * 50
    assert gate.cut(natural) is None
    for t in natural:
        gate.observe(t)
    assert not gate.open
    assert not gate.fired
    assert gate.cut([70] * 4000) is None


def test_soft_land_gate_pure_cut_and_commit_in_observe():
    gate = SoftLandGate(
        max_tokens=4096,
        reserve=1024,
        close=[10, DSV41_THINK_CLOSE_ID, 10],
        close_after_nl=[DSV41_THINK_CLOSE_ID, 10],
        boundary_ids=frozenset({10, 99}),
        nl_ids=frozenset({10}),
        ends=(1,),
    )
    for _ in range(2944):
        assert gate.cut([50]) is None
        gate.observe(50)
    res = gate.cut([51, 52, 10, 53, 54])
    assert res == (3, [DSV41_THINK_CLOSE_ID, 10])
    # Pure cut() must NOT mutate gate.fired before observe() commits the tokens!
    assert not gate.fired
    for t in [51, 52, 10, DSV41_THINK_CLOSE_ID, 10]:
        gate.observe(t)
    assert gate.fired and gate.forced_close and not gate.open


def test_soft_land_no_phantom_stage1_when_other_gate_pivots():
    warn_ids = [901, 902, 903, 904]
    pivot_ids = [801, 802, 803, 10]
    gate = SoftLandGate(
        max_tokens=8192,
        reserve=1920,
        close=[10, DSV41_THINK_CLOSE_ID, 10],
        close_after_nl=[DSV41_THINK_CLOSE_ID, 10],
        boundary_ids=frozenset({10}),
        nl_ids=frozenset({10}),
        ends=(1,),
        two_stage=True,
        warn=warn_ids,
        warn_after_nl=warn_ids,
    )
    for _ in range(gate.stage1_soft - 2):
        gate.observe(50)
    # Other gate (e.g., OverthinkLoopGuard) injects pivot_ids across stage1_soft boundary
    for t in pivot_ids:
        gate.observe(t)
    assert gate.stage == 0 and not gate.warned and not gate.fired
    # Actual warn_ids injection sets stage=1
    for t in warn_ids:
        gate.observe(t)
    assert gate.stage == 1 and gate.warned and gate.fired


def test_overthink_loop_guard_catches_16gram_rumination():
    guard = OverthinkLoopGuard(
        close=[10, DSV41_THINK_CLOSE_ID, 10],
        close_after_nl=[DSV41_THINK_CLOSE_ID, 10],
        boundary_ids=frozenset({10}),
        nl_ids=frozenset({10}),
        ends=(1,),
        v17_compat=True,
    )
    for i in range(1600):
        tok = 100 + ((i * 7 + (i // 29) * 13 + (i * i) % 37) % 900)
        assert guard.cut([tok]) is None
        guard.observe(tok)

    recurring_16 = list(range(500, 516))
    fired_at = None
    step = 0
    for cycle in range(8):
        filler = [700 + ((cycle * 37 + j) % 200) for j in range(48)]
        seq = recurring_16 + [550, 551, 10] + filler
        for tok in seq:
            step += 1
            cut = guard.cut([tok])
            if cut is not None:
                fired_at = (cycle, step, cut)
                break
            guard.observe(tok)
        if fired_at is not None:
            break
    assert fired_at is not None
    assert fired_at[2][1] == [DSV41_THINK_CLOSE_ID, 10]


def test_phase_split_and_literal_think_immunity():
    st_think = PhaseSplitState([12, DSV41_ASST_ID, DSV41_THINK_OPEN_ID])
    assert (st_think.had_think, st_think.think_open) == (True, True)
    assert st_think.effective_temperature(1.0, 0.10) == 1.0
    st_think.observe(DSV41_THINK_CLOSE_ID)
    assert (st_think.had_think, st_think.think_open) == (True, False)
    assert st_think.effective_temperature(1.0, 0.10) == 0.10
    # Emitting literal <think> inside answer parser code MUST NOT re-open think_open!
    st_think.observe(DSV41_THINK_OPEN_ID)
    assert (st_think.had_think, st_think.think_open) == (True, False)
    assert st_think.effective_temperature(1.0, 0.10) == 0.10

    # Continuation prompt where answer quoted <think> after </think> stays (True, False)!
    st_cont = PhaseSplitState([12, DSV41_ASST_ID, DSV41_THINK_OPEN_ID, 42, DSV41_THINK_CLOSE_ID, 99, DSV41_THINK_OPEN_ID])
    assert (st_cont.had_think, st_cont.think_open) == (True, False)

    # Non-thinking chat turn (<｜Assistant｜></think>) stays untouched even if <think> is mentioned!
    st_chat = PhaseSplitState([12, DSV41_ASST_ID, DSV41_THINK_CLOSE_ID])
    assert (st_chat.had_think, st_chat.think_open) == (False, False)
    st_chat.observe(DSV41_THINK_OPEN_ID)
    assert (st_chat.had_think, st_chat.think_open) == (False, False)
    assert st_chat.effective_nsigma(0.8, 2.8, 2.8, 0.10) == 0.0

    logits = torch.tensor([[10.0, 9.5, 0.0, 0.1, 0.2, -0.1, -0.2, 0.05]])
    masked = apply_top_nsigma_logits(logits, 2.0)
    assert torch.isfinite(masked[0, 0]) and torch.isfinite(masked[0, 1])
    assert not torch.isfinite(masked[0, 2])


def test_vllm_and_hf_logits_processor_adapter_and_eos_masking():
    proc = DSV41IQLogitsProcessor(
        max_tokens=2048,
        base_temperature=1.0,
        answer_temp=0.10,
        top_nsigma=2.5,
        soft_land_reserve=600,
        close_tokens=(DSV41_THINK_CLOSE_ID,),
        eos_ids=(1,),
    )
    # top_nsigma=2.5 must NOT leak into nsigma_ans unless top_nsigma_ans is explicitly passed
    assert proc.nsigma_think == 2.5 and proc.nsigma_ans == 0.0

    prompt = [5, DSV41_ASST_ID, DSV41_THINK_OPEN_ID]
    raw_logits = torch.tensor([8.0, 7.5, 0.0, -1.0, -2.0] + [0.0] * 20, dtype=torch.float32)

    out_think = proc(prompt, [42], raw_logits)
    assert out_think[0] == pytest.approx(8.0)

    # Step past soft_start (2048 - 600 - 75 = 1373) with non-repeating tokens: EOS (index 1) must be masked to -inf!
    past_near_cap = [100 + i for i in range(1400)]
    out_zone = proc(prompt, past_near_cap, raw_logits)
    assert out_zone[1] == float("-inf")

    # At hard_cut (1448): pre-sampling check forces DSV41_THINK_CLOSE_ID immediately without off-by-one!
    proc2 = DSV41IQLogitsProcessor(
        max_tokens=2048,
        base_temperature=1.0,
        soft_land_reserve=600,
        soft_land_adaptive=False,
        overthink_guard=False,
        close_tokens=(DSV41_THINK_CLOSE_ID,),
        eos_ids=(1,),
    )
    big_logits = torch.zeros(130000, dtype=torch.float32)
    out_hard = proc2(prompt, [100 + i for i in range(1447)], big_logits)
    assert out_hard[DSV41_THINK_CLOSE_ID] == 0.0
    assert not torch.isfinite(out_hard[42])
    # Next step ingests DSV41_THINK_CLOSE_ID and marks forced_close=True!
    _ = proc2(prompt, [100 + i for i in range(1447)] + [DSV41_THINK_CLOSE_ID], big_logits)
    assert proc2._soft_gate is not None and proc2._soft_gate.forced_close and proc2._soft_gate.fired


def test_deepconf_nested_boxed_and_ast_hash():
    k_frac, ok_f = extract_consensus_key("Therefore the probability is \\boxed{\\frac{3}{14}}.")
    assert ok_f and k_frac == "boxed:\\frac{3}{14}"

    k_py1, ok1 = extract_consensus_key("```python\ndef solve(x):\n    return x + 1\n```")
    k_py2, ok2 = extract_consensus_key("```python\n# comment\ndef solve(x):\n    return x + 1\n```")
    assert ok1 and ok2 and k_py1 == k_py2 and k_py1.startswith("py:")

    assert "Thinking budget" not in strip_internal_think_cues("Step 1" + SOFT_LAND_WARN_TEXT + "Summary")

    tracker = ConfTracker(group_size=4, tail_size=4)
    tracker.update([-0.1, -0.1, -0.8, -0.8, -0.8, -0.8, -0.05, -0.05],
                   [False, False, False, False, False, False, True, True])
    s = tracker.summary()
    assert s["lowest_group_logprob"] == pytest.approx(-0.8, abs=1e-5)
    assert s["answer_mean_logprob"] == pytest.approx(-0.05, abs=1e-5)

    py_cands = [
        {"index": 0, "result": {"content": "```python\ndef solve(:\n    pass\n```", "finish": "stop",
                                "completion_tokens": 900, "stats": {"deepconf": {"deepconf_score": -0.05}}}},
        {"index": 1, "result": {"content": "```python\ndef solve():\n    return 42\n```", "finish": "stop",
                                "completion_tokens": 950, "stats": {"deepconf": {"deepconf_score": -0.25}}}},
    ]
    win_py, _ = select_deepconf_winner(py_cands)
    assert win_py == 1

    done_valid = [
        {"index": 1, "key": "boxed:42", "tokens": 2000, "low_group_lp": -0.2},
        {"index": 2, "key": "boxed:42", "tokens": 2200, "low_group_lp": -0.25},
    ]
    assert should_prune_straggler(3500, True, -0.7, done_valid, 4)
    assert not should_prune_straggler(3500, False, -0.7, done_valid, 4)


def test_structured_code_tables_json_sql_and_dsml_zero_false_positives():
    """Verify zero false-positive cuts across C++ LUTs, ASCII boxes, wide Markdown tables, JSON arrays,
    pytest suites, SQL INSERT batches, Go error-handling files, HTML lists, and DSML tool calls."""
    ag = AnswerLoopGuard(
        think_end=DSV41_THINK_CLOSE_ID,
        eos_id=1,
        ends=(1,),
        non_alpha_ids=frozenset({10, 20, 21, 22}),
        dsml_id=DSV41_DSML_ID,
        already_in_answer=True,
    )
    assert ag.terminal is True
    # 500-token non-alphabetic LUT / table run (tokens 20, 21) must NOT trigger!
    assert ag.cut(list(range(100, 180)) + [20, 21] * 250) is None
    # DSML tool call containing arbitrary repeated tokens must NEVER be cut!
    assert ag.cut([30, DSV41_DSML_ID, 100] + [61, 62] * 400) is None
    # Genuine alphabetic verbatim loop ([61, 62] not in non_alpha_ids) STILL triggers cleanly!
    hit = ag.cut(list(range(100, 180)) + [61, 62] * 120)
    assert hit is not None and hit[1] == [1]

    tok_path = os.environ.get("DSV41_TOKENIZER_JSON", "")
    if tok_path and Path(tok_path).is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tok_path)
        b_ids, nl_ids = boundary_sets_for_tokenizer(tok)
        na_ids = non_alpha_ids_for_tokenizer(tok)
        samples = [
            "static const int LUT[300] = {\n" + ", ".join(["0"] * 300) + "\n};\n",
            "uint8_t HEX_LUT[256] = {" + ", ".join(["0x00"] * 256) + "};\n",
            "uint8_t FF_LUT[256] = {" + ", ".join(["0xFF"] * 256) + "};\n",
            "float ZERO_F[256] = {" + ", ".join(["0.0f"] * 256) + "};\n",
            "NONE_TBL = [" + ", ".join(["None"] * 256) + "]\n",
            "NULL_JSON = [" + ", ".join(["null"] * 256) + "]\n",
            "const U8_LUT: [u8; 256] = [" + ", ".join(["0u8"] * 256) + "];\n",
            "BOOL_TBL = [" + ", ".join(["False"] * 256) + "]\n",
            "+------------" * 16 + "+\n" + ("|   box      " * 16 + "|\n") * 6 + "+------------" * 16 + "+\n",
            "| " + " | ".join(f"c{i}" for i in range(120)) + " |\n| " + " | ".join(["---"] * 120) + " |\n",
            "[\n" + ",\n".join(
                f'  {{"id": "usr_{1000+i}", "role": "member", "active": true, "quota": {100+i}}}'
                for i in range(45)
            ) + "\n]\n",
            "\n\n".join(
                f"def test_case_{i}():\n    res = compute_value({i}, mode='strict')\n    assert res is not None and res >= 0"
                for i in range(30)
            ),
            "BEGIN;\n" + "\n".join(
                f"INSERT INTO audit_events (id, actor, action, status) VALUES ({i}, 'svc_{i}', 'READ_ITEM', 'OK');"
                for i in range(70)
            ) + "\nCOMMIT;\n",
            "\n\n".join(
                f"func HandleItem{i}(ctx context.Context, req *Request) (*Response, error) {{\n"
                f"    val, err := svc.Fetch(ctx, req.ID, {i})\n"
                f"    if err != nil {{\n        return nil, fmt.Errorf(\"item {i} failed: %w\", err)\n    }}\n"
                f"    return &Response{{Value: val}}, nil\n}}"
                for i in range(32)
            ),
            "<｜DSML｜ calls>\n" + "\n".join(
                f'<｜DSML｜ invoke name="edit_cfg">\n<｜DSML｜ parameter name="module" string="true">mod_{i}</｜DSML｜ parameter>\n</｜DSML｜ invoke>'
                for i in range(28)
            ) + "\n</｜DSML｜ calls>",
        ]
        for text in samples:
            ids = tok.encode(text, add_special_tokens=False).ids
            g_ans = AnswerLoopGuard(
                think_end=DSV41_THINK_CLOSE_ID,
                eos_id=1,
                ends=(1,),
                boundary_ids=b_ids,
                non_alpha_ids=na_ids,
                already_in_answer=True,
            )
            assert g_ans.cut(ids) is None, f"False positive in AnswerLoopGuard on sample: {text[:60]!r}"
            g_think = OverthinkLoopGuard(
                close=[DSV41_THINK_CLOSE_ID],
                boundary_ids=b_ids,
                nl_ids=nl_ids,
                non_alpha_ids=na_ids,
                ends=(1,),
            )
            assert g_think.cut(ids) is None, f"False positive in OverthinkLoopGuard on sample: {text[:60]!r}"


def test_round2_fp16_answer_temp_zero_and_monotonic_cues():
    """Verify fp16 softmax safety at answer_temp=0.0 / 0.05, sole-EOS finite row safety,
    char-by-char prefix monotonicity of visible_reasoning_without_cues, and answer_loop_cut penalty."""
    from dsv41_iq.core import DSV41_ASST_ID, DSV41_THINK_OPEN_ID, LOOP_PIVOT_TEXT, visible_reasoning_without_cues

    # 1. fp16 logits with multiple entries >= 1.0 must NEVER overflow to +inf / NaN at answer_temp=0.0 or 0.05!
    fp16_logits = torch.tensor([[-2.0, 1.5, 4.25, 3.75, -0.5]], dtype=torch.float16)
    prompt = [DSV41_ASST_ID, DSV41_THINK_OPEN_ID, 50, DSV41_THINK_CLOSE_ID]
    for ans_t in (0.0, 0.05, 0.10):
        proc = DSV41IQLogitsProcessor(
            max_tokens=4096,
            soft_land_reserve=0,
            overthink_guard=False,
            answer_loop_guard=False,
            base_temperature=1.0,
            answer_temp=ans_t,
        )
        out = proc(prompt, [], fp16_logits)
        probs = torch.softmax(out.float(), dim=-1)
        assert not torch.isnan(probs).any()
        assert int(torch.argmax(probs, dim=-1).item()) == 2
        if ans_t == 0.0:
            assert probs[0, 2].item() == pytest.approx(1.0)

    # 2. Sole-EOS finite row must NOT become all -inf when premature-EOS mask runs
    sole_eos = torch.full((1, 16), float("-inf"), dtype=torch.float16)
    sole_eos[0, 1] = 0.0
    proc_eos = DSV41IQLogitsProcessor(
        max_tokens=2048,
        soft_land_reserve=512,
        soft_land_two_stage=False,
        soft_land_adaptive=False,
        overthink_guard=False,
        answer_loop_guard=False,
        eos_ids=(1,),
        close_tokens=[DSV41_THINK_CLOSE_ID],
    )
    out_eos = proc_eos([DSV41_ASST_ID, DSV41_THINK_OPEN_ID], [10] * 1500, sole_eos)
    assert torch.isfinite(out_eos).any()

    # 3. Prefix monotonicity on '[[' and '[Thinking [Loop'
    for full in ("[[", "[" + SOFT_LAND_WARN_TEXT + "Tail", "A\n[Thinking [Loop" + LOOP_PIVOT_TEXT + "B"):
        prev = ""
        for k in range(len(full) + 1):
            cur = visible_reasoning_without_cues(full[:k], finished=False)
            assert cur.startswith(prev)
            prev = cur
        fin = visible_reasoning_without_cues(full, finished=True)
        assert fin.startswith(prev)

    # 4. answer_loop_cut de-prioritized in select_deepconf_winner
    win, _ = select_deepconf_winner([
        {"index": 0, "result": {"content": "\\boxed{99}", "finish": "stop", "completion_tokens": 500,
                                "stats": {"answer_loop_cut": 3, "deepconf": {"deepconf_score": -0.01}}}},
        {"index": 1, "result": {"content": "\\boxed{42}", "finish": "stop", "completion_tokens": 400,
                                "stats": {"deepconf": {"deepconf_score": -0.25}}}},
    ])
    assert win == 1

    # 5. 128K (max_tokens=131072, effort=max) adaptive reserve scales to 8192 while keeping 64K at 6144
    from dsv41_iq.core import adaptive_reserve_for
    assert adaptive_reserve_for(1920, 65536, adaptive=True) == 6144
    assert adaptive_reserve_for(1920, 131072, adaptive=True) == 8192


