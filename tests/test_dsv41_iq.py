from __future__ import annotations

import pytest
import torch

from dsv41_iq import (
    DSV41_ASST_ID,
    DSV41_THINK_CLOSE_ID,
    DSV41_THINK_OPEN_ID,
    ConfTracker,
    OverthinkLoopGuard,
    PhaseSplitState,
    SoftLandGate,
    apply_top_nsigma_logits,
    select_deepconf_winner,
    should_prune_straggler,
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


def test_soft_land_gate_boundary_aligned_cut():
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
    assert gate.fired


def test_overthink_loop_guard_catches_16gram_rumination():
    guard = OverthinkLoopGuard(
        close=[10, DSV41_THINK_CLOSE_ID, 10],
        close_after_nl=[DSV41_THINK_CLOSE_ID, 10],
        boundary_ids=frozenset({10}),
        nl_ids=frozenset({10}),
        ends=(1,),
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


def test_phase_split_and_top_nsigma():
    st_think = PhaseSplitState([12, DSV41_ASST_ID, DSV41_THINK_OPEN_ID])
    assert (st_think.had_think, st_think.think_open) == (True, True)
    assert st_think.effective_temperature(1.0, 0.10) == 1.0
    st_think.observe(DSV41_THINK_CLOSE_ID)
    assert (st_think.had_think, st_think.think_open) == (True, False)
    assert st_think.effective_temperature(1.0, 0.10) == 0.10
    # Caller passing stricter temperature=0.05 must not be widened
    assert st_think.effective_temperature(0.05, 0.10) == 0.05

    # Non-thinking chat turn (<｜Assistant｜></think>) stays untouched!
    st_chat = PhaseSplitState([12, DSV41_ASST_ID, DSV41_THINK_CLOSE_ID])
    assert (st_chat.had_think, st_chat.think_open) == (False, False)
    assert st_chat.effective_temperature(1.0, 0.10) == 1.0

    logits = torch.tensor([[10.0, 9.5, 0.0, 0.1, 0.2, -0.1, -0.2, 0.05]])
    masked = apply_top_nsigma_logits(logits, 2.0)
    assert torch.isfinite(masked[0, 0]) and torch.isfinite(masked[0, 1])
    assert not torch.isfinite(masked[0, 2])


def test_vllm_and_hf_logits_processor_adapter():
    proc = DSV41IQLogitsProcessor(
        max_tokens=2048,
        base_temperature=1.0,
        answer_temp=0.10,
        top_nsigma=2.5,
        soft_land_reserve=600,
        close_tokens=(DSV41_THINK_CLOSE_ID,),
    )
    prompt = [5, DSV41_ASST_ID, DSV41_THINK_OPEN_ID]
    raw_logits = torch.tensor([8.0, 7.5, 0.0, -1.0, -2.0] + [0.0] * 20, dtype=torch.float32)

    # Inside <think>: Top-n*sigma masks tail, temperature stays 1.0 (unscaled)
    out_think = proc(prompt, [42], raw_logits)
    assert out_think[0] == pytest.approx(8.0)

    # After </think>: logits rescaled by 1.0 / 0.10 = 10x for sharp synthesis
    out_ans = proc(prompt, [42, DSV41_THINK_CLOSE_ID, 43], raw_logits)
    assert out_ans[0] == pytest.approx(80.0)


def test_deepconf_consensus_and_ast_filter():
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
    assert should_prune_straggler(3500, True, -0.5, done_valid, 4)
    assert not should_prune_straggler(3500, False, -0.5, done_valid, 4)
