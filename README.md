# DeepSeek-V4.1-Flash IQ Boost Recipe (`dsv41-flash-iq-boost` `v0.2.0`)

**[English](README.md) | [한국어 (Korean)](README.ko.md)**

> **Training-free, zero-weight-modification, zero-speed-penalty inference safety net for `DeepSeek-V4.1-Flash` (`DeepSeek-V4.1-Flash-1017`)** — verified across **full official benchmark splits** (`LiveCodeBench v6` full 175, `AIME 2024` full 30, `AIME 2025` full 30, `GPQA-Diamond` full 198, `MMLU-Pro` 210, `Google IFEval` full 541), **2,640 fixed-`<think>` answer resamples**, **`max_tokens = 65,536` operational cap controls**, **1,072 creative/roleplay diversity runs**, and **two rounds of independent adversarial code & statistical auditing**.

![Official & Uncensored Full-Split Benchmark Audit](assets/chart1_hero_benchmarks.png)
![Controlled Single-Factor Deconfounding, 64K Control & Creative Diversity](assets/chart2_uncensored_comeback.png)
![v0.2.0 Zero-Loss Inference Safety-Net Pipeline](assets/chart3_how_it_works.png)

---

## What Changed in `v0.2.0` (`gate_only` Default Recipe)?

Following independent external methodological reviews and a full single-factor deconfounding study ([`results/audit_v02_summary.json`](results/audit_v02_summary.json)), `v0.2.0` separates **what genuinely drives reasoning gains** from **what caused silent side effects** in `v0.1.0`:

1. **`2,640` Fixed-`<think>` Answer Resamples Prove Global `T_answer = 0.10` & `Top-2.8σ` Add `0.00%p` Accuracy**:
   - Holding `240` natural `<think>` traces fixed and resampling only the post-`</think>` answer across 6 `(T_ans, σ)` arms (`T=1.0, 0.3, 0.1, 0.0` and `σ=0, 2.8`), **every single arm scored the exact same `93.33%` (`224/240`, `+0` wins / `-0` losses, `p = 1.0000`)**.
   - On full splits (`n = 1,196` Official reasoning), adding `T_ans=0.10 + Top-2.8σ` on top of the budget/loop gates yielded `+13 / -11` (`p = 0.839`, problem-clustered `+9 / -10`, `p = 1.000`) — **statistically zero**, while **reducing creative/roleplay lexical diversity (`distinct-3` `-2.11%p`, `80.15% -> 78.04%`)** on uncensored writing!
   - **`v0.2.0` Solution**: Global `ANSWER_TEMP` and `TOP_NSIGMA` are **disabled by default** (available strictly opt-in per request via `answer_temperature` / `top_nsigma_think`), and `Top-nσ` is now **100% `0-ULP` bit-identical untouched** on `thinking=False` chat at **every** temperature (`16/16` SHA-exact at `T=0.8`).
2. **Two-Stage Summarizing `SoftLandGate` + `max_tokens`-Adaptive Reserve Cuts Post-Landing Truncations by `85%–100%`**:
   - Instead of abruptly closing `</think>` with a fixed `1,920`-token reserve (which left `13` truncated answers in `v0.1.0`), `v0.2.0` scales the reserve automatically (`2,560 @ 16K`, `4,096 @ 24K–32K`, `6,144 @ >=48K`) and injects a **Stage-1 in-think wrap-up cue** `512–640` tokens before `hard_cut`.
   - **`54.7%` (`52/95`) of budget-approaching traces summarize and close `</think>` naturally after Stage 1**; Stage 2 + premature-`EOS` interception guarantees a clean answer transition if `<think>` stays open. Post-landing length truncations drop **`13 -> 2` (`-85%`) on Official** and **`13 -> 0` (`-100%`) on Uncensored**.
3. **Prompt-Decontaminated 20-Gram `LoopPivot` + Terminal DSML-Safe `AnswerLoopGuard` -> Zero Losses (`+43 / -0`)**:
   - Excludes prompt 20-grams (so quoting IUPAC formulas, identifiers, or multiple-choice options never false-triggers), upgrades rumination detection to 20-grams with a Stage-1 pivot window, and adds a **terminal (`terminal=True`), verbatim-only post-`</think>` `AnswerLoopGuard`** that exempts 256-element alphanumeric code/JSON LUTs (`0`, `0x00`, `0xFF`, `0.0f`, `None`, `null`, `0u8`, `False`), wide Markdown tables, and `<｜DSML｜` tool calls.
   - Across **`1,899` paired reasoning runs** (`1,196` Official + `703` Uncensored), `v0.2.0` (`gate_only`) achieves **`+43` wins and `0` losses (`43 : 0`)** over Stock!

---

## Full-Split Benchmark & Control Results ([`results/audit_v02_summary.json`](results/audit_v02_summary.json))

### 1. Official `DeepSeek-V4.1-Flash-1017` (`n = 1,196` Reasoning + `541` IFEval = `1,737` Runs/Arm)

| Official Benchmark (Full Split) | Runs | Stock (`T=1.0`) | `v0.1.0` (Gate + `T=0.1` + `2.8σ`) | **`v0.2.0` (`gate_only`)** | `Stock -> v0.2.0` (`+W / -L`) | Empty (`Stock -> v0.2`) | Truncated (`Stock -> v0.1 -> v0.2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LiveCodeBench v6` (Full 175 × 2)** | `350` | `307/350` (`87.71%`) | `320/350` (`91.43%`) | **`320/350` (`91.43%`)** | **`+3.71%p` (`+13 / -0`)** | `28 -> 0` | `29 -> 8 -> 2` |
| **`AIME 2024` (Full 30 × 4)** | `120` | `116/120` (`96.67%`) | `120/120` (`100.0%`) | **`118/120` (`98.33%`)** | **`+1.67%p` (`+2 / -0`)** | `4 -> 0` | `4 -> 0 -> 0` |
| **`AIME 2025` (Full 30 × 4)** | `120` | `118/120` (`98.33%`) | `118/120` (`98.33%`) | **`119/120` (`99.17%`)** | **`+0.83%p` (`+1 / -0`)** | `1 -> 0` | `1 -> 0 -> 0` |
| **`GPQA-Diamond` (Full 198 × 2)** | `396` | `345/396` (`87.12%`) | `353/396` (`89.14%`) | **`358/396` (`90.40%`)** | **`+3.28%p` (`+13 / -0`)** | `32 -> 0` | `33 -> 4 -> 0` |
| **`MMLU-Pro` (14-Domain 210 × 1)** | `210` | `181/210` (`86.19%`) | `182/210` (`86.67%`) | **`183/210` (`87.14%`)** | **`+0.95%p` (`+2 / -0`)** | `4 -> 0` | `4 -> 1 -> 0` |
| **Pooled Reasoning (`5` Suites)** | **`1,196`** | `1,067/1,196` (`89.21%`) | `1,093/1,196` (`91.39%`) | **`1,098/1,196` (`91.81%`)** | **`+2.59%p` (`+31 / -0`)** | **`69 -> 0`** | **`71 -> 13 -> 2` (`-85%`)** |
| **`Google IFEval` (Full 541 Strict / Loose)** | `541` | `94.82%` / `96.49%` | `95.38%` / `96.49%` | **`95.19%` / `96.49%`** | **`+0.37%p` Strict** | `1 -> 0` | `1 -> 0 -> 0` |
| **All 6 Benchmarks Combined** | **`1,737`** | `1,580/1,737` (`90.96%`) | `1,609/1,737` (`92.63%`) | **`1,613/1,737` (`92.86%`)** | **`+1.90%p`** | **`70 -> 0`** | **`72 -> 13 -> 2`** |

- **Rigorous Multi-Level Hypothesis Tests (`Stock` vs `v0.2.0` Official Reasoning)**:
  - Pooled paired McNemar (`n = 1,196`): **`+31` wins / `0` losses (`p = 9.31 × 10⁻¹⁰`)**
  - Problem-clustered McNemar (`n = 643` unique questions): **`+22` improved / `0` degraded (`p = 4.77 × 10⁻⁷`)**
  - True strict holdout (excluding `all33`, `aime25`, and exact `gpqa_diamond_40` `orig_idx` items; `n = 930`): **`88.28% -> 90.97%` (`+25` wins / `0` losses, `p = 5.96 × 10⁻⁸`)**

### 2. Uncensored / Abliterated `DeepSeek-V4.1-Flash-1017` (`ABLIT-KL-NVFP4`, `n = 1,244` Runs/Arm)

| Official Benchmark (Full Split) | Runs | Uncensored Stock | **`v0.2.0` (`gate_only`)** | Delta (`+W / -L`) | Exact McNemar `p` | Empty | Truncated (`Stock -> v0.1 -> v0.2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LiveCodeBench v6` (Full 175)** | `175` | `153/175` (`87.43%`) | **`156/175` (`89.14%`)** | **`+1.71%p` (`+3 / -0`)** | `0.250` | `14 -> 0` | `14 -> 7 -> 0` |
| **`GPQA-Diamond` (Full 198)** | `198` | `168/198` (`84.85%`) | **`176/198` (`88.89%`)** | **`+4.04%p` (`+8 / -0`)** | **`0.00781`** | `20 -> 0` | `20 -> 4 -> 0` |
| **`AIME 2024 + 2025` (60 × 2)** | `120` | `118/120` (`98.33%`) | **`119/120` (`99.17%`)** | **`+0.83%p` (`+1 / -0`)** | `1.000` | `2 -> 0` | `2 -> 0 -> 0` |
| **`MMLU-Pro` (210)** | `210` | `180/210` (`85.71%`) | **`180/210` (`85.71%`)** | `0.00%p` (`+0 / -0`) | `1.000` | `4 -> 0` | `4 -> 2 -> 0` |
| **Pooled Reasoning (`n = 703`)** | **`703`** | `619/703` (`88.05%`) | **`631/703` (`89.76%`)** | **`+1.71%p` (`+12 / -0`)** | **`0.000488`** | **`40 -> 0`** | **`40 -> 13 -> 0` (`-100%`)** |
| **`Google IFEval` (Full 541 Strict / Loose)** | `541` | `94.82%` / `96.12%` | **`94.64%` / `96.49%`** | **`+0.37%p` Loose** | `1.000` | `1 -> 0` | `1 -> 0 -> 0` |

### 3. Missing Controls: `max_tokens = 65,536` Operational Budget, `vLLM` Precision, & Practical Stress

- **`64K` (`max_tokens = 65,536`) Operational Cap Control**: Re-running the `41` Official and `30` Uncensored empty-prone items at `max_tokens = 65,536` shows `75.6%` (`31/41`) resolve naturally given a `64K` cap — **but `10/41` (`24.4%`, including `8/16 = 50%` of `LCB` items!) and `2/30` Uncensored items STILL burn all `65,536` tokens in `<think>` with empty answers**. `v0.2.0 @ 64K` achieves **`0` empty replies, `0` truncations, `LCB 7/16 -> 10/16`**, and **`-10.1%` fewer tokens** (`43,984 -> 39,559`).
- **`vLLM` (`Marlin-KV4`, `TP=4`) Cross-Engine Control**: Running `20` empty-prone items on `vLLM` produces **`16/20` (`80.0%`) cap-hit empty replies**, confirming overthinking cap-hits are checkpoint-intrinsic rather than engine quantization artifacts.
- **Practical Long-Code & Iterative Casework Stress**: On `long_code_6` (`MiniSQL`, `BPlusTree`, symbolic differentiator, `Raft` simulator, `Thompson NFA` regex engine, `TieredCache` with self-tests), Stock passes `7/12` (`3` empty, `5` truncated) vs **`v0.2.0` `8/12` (`0` empty, `0` false loop cuts)**; on `casework_6` (`×2` seeds), both score **`12/12` (`100%`)** with **`0` false loop cuts**.
- **Documented Negative Hypotheses ([`results/ablation_5ideas_195.json`](results/ablation_5ideas_195.json))**: Selective `Soft Thinking` (`K=6`, `-18.38%p`, `p=0.0001` — breaks discrete `Engram` hash lookups at Layers 2 & 23) and `CSA2` `index_topk` `512 -> 2048` (`-3.68%p`, `-39.5%` tok/s — softmax attention-entropy dilution) remain documented so practitioners avoid repeating them.

---

## Quick Start & Integration

### Option A: Native `TensorFold` (`0-ULP` `DSpark` & `FILL_PACK` Synchronized)

Apply the 7-commit patch series in [`tensorfold/patches/`](tensorfold/patches/) (or see [`tensorfold/README.md`](tensorfold/README.md)) and launch with the zero-loss `gate_only` recipe:

```bash
export TF_DSV41_SOFT_LAND_RESERVE=1920
export TF_DSV41_SOFT_LAND_TWO_STAGE=1
export TF_DSV41_SOFT_LAND_ADAPTIVE=1
export TF_DSV41_OVERTHINK_GUARD=1
export TF_DSV41_LOOP_PIVOT=1
export TF_DSV41_ANSWER_LOOP_GUARD=1
```

### Option B: `vLLM` / `SGLang` / HuggingFace `transformers` (`pip install -e .`)

```python
from dsv41_iq import (
    LOOP_PIVOT_AFTER_NL_TEXT,
    LOOP_PIVOT_TEXT,
    SOFT_LAND_WARN_AFTER_NL_TEXT,
    SOFT_LAND_WARN_TEXT,
    boundary_sets_for_tokenizer,
    non_alpha_ids_for_tokenizer,
)
from dsv41_iq.integrations import DSV41IQLogitsProcessor

boundary_ids, nl_ids = boundary_sets_for_tokenizer(tokenizer)
non_alpha_ids = non_alpha_ids_for_tokenizer(tokenizer)
enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
nl_tok = enc("\n")[-1]

proc = DSV41IQLogitsProcessor(
    max_tokens=32768,
    base_temperature=1.0,
    answer_temp=None,          # v0.2.0 default: preserve caller temperature (zero diversity loss)
    top_nsigma=0.0,            # opt-in per request if desired
    soft_land_reserve=1920,
    soft_land_two_stage=True,
    soft_land_adaptive=True,
    overthink_guard=True,
    loop_pivot=True,
    answer_loop_guard=True,
    close_tokens=(nl_tok, 128822, nl_tok),
    close_after_nl=(128822, nl_tok),
    warn_tokens=enc(SOFT_LAND_WARN_TEXT),
    warn_after_nl=enc(SOFT_LAND_WARN_AFTER_NL_TEXT),
    pivot_tokens=enc(LOOP_PIVOT_TEXT),
    pivot_after_nl=enc(LOOP_PIVOT_AFTER_NL_TEXT),
    boundary_ids=boundary_ids,
    nl_ids=nl_ids,
    non_alpha_ids=non_alpha_ids,
)
# Pass `logits_processors=[proc]` per request in vLLM SamplingParams or HF model.generate(...)
```

### Option C: Zero-Patch Client Wrapper for Any OpenAI-Compatible Endpoint

```python
from dsv41_iq.proxy import complete_with_iq_boost

res = complete_with_iq_boost(
    base_url="http://127.0.0.1:8000",
    model="DeepSeek-V4.1-Flash-1017",
    messages=[{"role": "user", "content": "Solve this competitive programming problem in Python..."}],
    max_tokens=32768,
    think_temperature=1.0,
    answer_temperature=None,   # keeps caller temperature intact; two-stage + adaptive SoftLand active
    soft_land_reserve=1920,
)
print(res["content"])
```

### Run Unit Tests

```bash
pip install -e ".[dev]"
pytest -q
```

---

## License

MIT License. See [LICENSE](LICENSE).
