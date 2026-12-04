# DeepSeek-V4.1-Flash IQ Boost Recipe (`dsv41-flash-iq-boost`)

**[English](README.md) | [한국어 (Korean)](README.ko.md)**

> **Training-free, zero-weight-modification, zero-speed-penalty inference recipe for `DeepSeek-V4.1-Flash` (`DeepSeek-V4.1-Flash-1017`)** — verified across **5,962 completions on 5 full official benchmarks** (`LiveCodeBench v6` full 175, `AIME 2024` full 30, `AIME 2025` full 30, `GPQA-Diamond` full 198, `Google IFEval` full 541, plus `MMLU-Pro`) on both **Official** and **Uncensored / Abliterated** checkpoints.

![Official Full-Split Benchmark Results](assets/chart1_hero_benchmarks.png)
![Uncensored + IQ Boost vs Official Stock](assets/chart2_uncensored_comeback.png)
![4-Stage Decoding Pipeline Architecture](assets/chart3_how_it_works.png)

---

## Why Does Stock `DeepSeek-V4.1-Flash` Underperform Its True Capability?

When we audited every single failure of stock `DeepSeek-V4.1-Flash-1017` (`temperature=1.0, top_p=1.0`), a striking pattern emerged:
- Whenever the model **naturally closes `</think>` and commits a final answer**, its underlying accuracy is already near-ceiling (**`100%` on `AIME`, `94%+` on `LiveCodeBench`, `95%+` on `GPQA-Diamond`**).
- **~80% of all failures** are **not** reasoning errors — the model solves the problem inside `<think>`, enters a self-doubt / verification rumination loop (*"Wait, let me double-check N=1..."*), hits `max_tokens`, and **emits an empty answer (`content = ""`)**.
- **~20% of all failures** are **post-`</think>` sampling noise** — standard OpenAI-compatible servers apply a single uniform `temperature=1.0` across the entire response. While `T=1.0` helps exploration inside `<think>`, keeping `T=1.0` while typing final Python code or symbolic math introduces 1-token boundary typos (`<` vs `<=`) and tail-logit slips.

---

## The Winning Training-Free Stack (`$0` Retraining, `0 GB` Weights, `0%` Speed Penalty)

```mermaid
flowchart LR
    A["Prompt (<think> open)"] --> B["Exploratory Reasoning (T = 1.0 + Top-2.8σ)"]
    B --> C{"Natural </think> OR OverthinkLoopGuard OR SoftLand (max - 1920)?"}
    C -- "Natural Close (85-90%): 0-ULP Untouched" --> D["Sharp Answer Synthesis (T_answer = 0.10 + Top-2.8σ)"]
    C -- "Boundary-Aligned \n</think>\n Injection" --> D
    D --> E["Committed Code / Math / Answer (0% Empty Replies, Higher Speculative Acceptance)"]
```

1. **Boundary-Aligned `</think>` Soft-Landing (`SoftLandGate`, `reserve = 1920`)**
   - **Zero-touch (`0-ULP` bit-identical)** whenever `<think>` finishes naturally before `max_tokens - 1920`.
   - When an extended `<think>` trace enters `[hard_cut - 192, hard_cut]`, cleanly injects `\n</think>\n` at the first newline or sentence boundary so the model always has `1,920` tokens reserved to synthesize its final code or answer.
2. **16-Gram Rumination & Cycle Escape (`OverthinkLoopGuard`)**
   - Catches short verbatim cycles (`period <= 12, run >= 192`), medium/long verbatim repeats (`>= 512` tokens), and **non-verbatim recurring 16-gram rumination loops** (`>= 6` spaced occurrences inside a `2,560`-token window after `1,536` warm tokens), transitioning cleanly into answer synthesis instead of burning 32k tokens.
3. **Phase-Split Decoding (`T_think = 1.0 -> T_answer = 0.10`) + Full-Vocab `Top-nσ` Filtering (`n_sigma = 2.8`)**
   - Preserves full exploratory diversity inside `<think>`, then switches **both target sampling and speculative drafting (`DSpark` / `MTP`)** to `T_answer = 0.10` once `</think>` (`id=128822`) closes — while leaving `thinking=False` chat completely untouched (`0-ULP` identical).
   - Masks Gaussian logit tail noise below `max(z) - 2.8 * std(z)` across the full vocabulary. Because the drafter and target sharpen together after `</think>`, **speculative draft acceptance actually increases** (`77.58% -> 77.83%`).
4. **Optional Engine-Native `DeepConf` (`N = 4`) Consensus**
   - Tracks sliding-window `256`-token lowest-group log-probabilities, prunes low-confidence straggler `<think>` tracks online, and selects the final answer via confidence-weighted consensus + Python `ast.parse` syntax verification.

---

## Full Official Benchmark Results (`5,962` Completions)

All evaluations use **100% full official benchmark splits** (zero subset cherry-picking) under stock default sampling (`temperature = 1.0, top_p = 1.0, reasoning_effort = "high"`) on `8x NVIDIA RTX PRO 6000 Blackwell` (`NVFP4`, `TP=8`). Raw summary data: [`results/official_full_5962.json`](results/official_full_5962.json).

### 1. Official `DeepSeek-V4.1-Flash-1017` (`n = 1,737` Paired Runs per Arm)

| Official Benchmark (Full Split) | Seeds / Runs | Stock Default | **IQ Boost (① + ②)** | Delta (`+Wins / -Losses`) | Exact Two-Sided McNemar `p` | Empty Replies (`Stock -> Boost`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LiveCodeBench v6` (Full 175)** | `x2` (`n=350`) | `306/350` (`87.43%`) | **`320/350` (`91.43%`)** | **`+4.00%p`** (**`+15 / -1`**) | **`p = 0.00052`** | `28 -> 0` |
| ├─ `LCB v6 Hard` (All 80) | `x2` (`n=160`) | `120/160` (`75.00%`) | **`130/160` (`81.25%`)** | **`+6.25%p`** (`+11 / -1`) | **`p = 0.00635`** | `26 -> 0` |
| ├─ `LCB v6 Medium` (All 52) | `x2` (`n=104`) | `100/104` (`96.16%`) | **`104/104` (`100.00%`)** | **`+3.84%p`** (`+4 / -0`) | `p = 0.125` | `2 -> 0` |
| └─ `LCB v6 Easy` (All 43) | `x2` (`n=86`) | `86/86` (`100.00%`) | **`86/86` (`100.00%`)** | `0.00%p` (`0 / 0`) | `p = 1.000` | `0 -> 0` |
| **`AIME 2024` (Full 30)** | `x4` (`n=120`) | `116/120` (`96.67%`, `Maj@4` `29/30`) | **`120/120` (`100.00%`, `Maj@4` `30/30`)** | **`+3.33%p`** (`+4 / -0`) | `p = 0.125` | `4 -> 0` |
| **`AIME 2025` (Full 30)** | `x4` (`n=120`) | `118/120` (`98.33%`, `Maj@4` `30/30`) | **`118/120` (`98.33%`, `Maj@4` `30/30`)** | `0.00%p` (`+1 / -1`) | `p = 1.000` | `1 -> 0` |
| **`AIME 2024 + 2025 Combined` (60)** | `x4` (`n=240`) | `234/240` (`97.50%`, `Maj@4` `59/60`) | **`238/240` (`99.17%`, `Maj@4` `60/60`)** | **`+1.67%p`** (`+5 / -1`) | `p = 0.219` | `5 -> 0` |
| **`GPQA-Diamond` (Full 198)** | `x2` (`n=396`) | `345/396` (`87.12%`) | **`353/396` (`89.14%`)** | **`+2.02%p`** (`+11 / -3`) | `p = 0.057` | `32 -> 0` |
| **`MMLU-Pro` (14-Domain Stratified 210)** | `x1` (`n=210`) | `181/210` (`86.19%`) | **`182/210` (`86.67%`)** | **`+0.48%p`** (`+1 / -0`) | `p = 1.000` | `4 -> 0` |
| **`Google IFEval` (Full 541, Strict / Loose)** | `x1` (`n=541`) | `95.01%` / `96.49%` | **`95.01%` / `96.49%`** | **`0.00%p` (Zero Regression)** | `p = 1.000` | `1 -> 0` |
| **Pooled All Reasoning (`n = 1,196`)** | **`1,196`** | `1,066/1,196` (`89.13%`) | **`1,093/1,196` (`91.39%`)** | **`+2.26%p` (`+32 / -5`, `6.4:1`)** | **`p = 0.000007`** | **`69 -> 0`** |
| **Pooled All Benchmarks (`n = 1,737`)** | **`1,737`** | `1,580/1,737` (`90.96%`) | **`1,607/1,737` (`92.52%`)** | **`+1.55%p` (`+36 / -9`)** | **`p = 0.000066`** | **`70 -> 0`** |

- **Extreme `reasoning_effort="max"` Stress Test (`LCB R13 Hard x 2 seeds`, [`results/ablation_5ideas_195.json`](results/ablation_5ideas_195.json))**: Stock collapses to **`15/26 (57.69%)`** due to overthinking cap-hits; **IQ Boost jumps to `23/26 (88.46%, +30.77%p, +8 wins / 0 losses, p = 0.0078)`**.

### 2. Uncensored / Abliterated `DeepSeek-V4.1-Flash-1017` (`ABLIT-KL-NVFP4`, `n = 1,244` Paired Runs)

Refusal abliteration (`rank-1` projection on residual output matrices) typically increases tail-logit entropy, causing slightly higher rambling and format drift at `T=1.0`. **Phase-Split (`T_answer=0.10`) + `Top-2.8σ` + `SoftLand` directly neutralizes abliteration tail drift**, pushing the abliterated model **past stock Official `DeepSeek-V4.1-Flash-1017`**:

| Official Benchmark (Full Split) | Runs | Abliterated Stock | **Abliterated + IQ Boost** | Delta (`+Wins / -Losses`) | McNemar `p` | Empty Replies |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LiveCodeBench v6` (Full 175)** | `175` | `154/175` (`88.00%`) | **`160/175` (`91.43%`)** | **`+3.43%p` (`+6 / -0`)** | **`p = 0.03125`** | `14 -> 0` |
| **`GPQA-Diamond` (Full 198)** | `198` | `168/198` (`84.85%`) | **`179/198` (`90.40%`)** | **`+5.56%p` (`+14 / -3`)** | **`p = 0.01273`** | `20 -> 0` |
| **`AIME 2024 + 2025` (Full 60 x 2)** | `120` | `118/120` (`98.33%`) | `117/120` (`97.50%`, `Maj@2` `98.3%`) | `-0.83%p` (`+1 / -2`) | `p = 1.000` | `2 -> 0` |
| **`MMLU-Pro` (210)** | `210` | `180/210` (`85.71%`) | `179/210` (`85.24%`) | `-0.48%p` (`+1 / -2`) | `p = 1.000` | `4 -> 0` |
| **`Google IFEval` (Full 541 Strict)** | `541` | `512/541` (`94.64%`) | **`515/541` (`95.19%`)** | **`+0.55%p` (`+6 / -3`)** | `p = 0.508` | `1 -> 0` |
| **Pooled All Uncensored (`n = 1,244`)** | **`1,244`** | `1,132/1,244` (`91.00%`) | **`1,150/1,244` (`92.44%`)** | **`+1.45%p` (`+28 / -10`)** | **`p = 0.00510`** | **`41 -> 0`** |

> Across all **`2,981` boosted completions** (`1,737` official + `1,244` uncensored), **empty/truncated replies dropped from `111` to `0` (`0.00%`)**, while `DSpark` speculative acceptance rose (`77.58% -> 77.83%`) and non-thinking `thinking=False` outputs remained **100% bit-for-bit identical**.

---

## Controlled 5-Idea Ablation & Important Negative Findings

Before selecting the final stack, we implemented and ablated **five** training-free inference hypotheses ([`results/ablation_5ideas_195.json`](results/ablation_5ideas_195.json)). Two popular ideas from dense-model literature **degraded** `DeepSeek-V4.1-Flash` without retraining — we document both negative results so others do not repeat them:

| Arm | Hypothesis Tested | Pooled Score | McNemar `p` vs Stock | Verdict & Architectural Root Cause |
| :--- | :--- | :---: | :---: | :--- |
| `stock_v16` | Unmodified Baseline | `82.56%` (`161/195`) | — | 79.4% of errors are `<think>` cap-hit empty replies |
| `iq1` | **① `SoftLand(1920) + OverthinkGuard`** | **`89.23%` (`174/195`)** | **`p = 0.0002` (`+13/-0`)** | **Adopted** (`AIME25` `30/30 = 100%`, `GPQA40` `95.0%`) |
| `iq2` | **② `PhaseSplit(T=0.10) + Top-2.8σ`** | **`87.50%` (`119/136`)** | `p = 0.688` (Seed SD -> `0.0%`) | **Adopted** (`DSpark` acceptance `+0.74%p`, strong synergy with ①) |
| **`iq_combo`** | **① + ② Combined (`N=1` Production Stack)** | **`91.28%` (`178/195`)** | **`p = 0.0001` (`+18/-1`)** | **Champion (`+8.72%p` on hard coding/math, `1x` cost)** |
| `iq5` | **⑤ `DeepConf (N=4)` + ① + ②** | **`91.26%` (`94/103`)** | `AIME25` **`30/30 (100%)`** | **Optional** (`4x` compute; use per-request for Olympiad math) |
| `iq3` | ③ Selective `Soft Thinking` (`K=6, p_1<0.75`) | `67.65%` (`92/136`) | `p = 0.0001` (**Regression**) | **Rejected**: Continuous top-6 token mixtures in `b.X` desynchronize from **discrete `Engram` N-gram hash lookups at Layers 2 & 23** and shrink 4-stream `mHC` norms, causing 39 premature `<think>` EOS stops |
| `iq4` | ④ `CSA2` Sparse Attention `index_topk` `512 -> 2048` | `82.35%` (`112/136`) | `p = 0.302` (`-39.5%` tok/s) | **Rejected**: **Attention-Entropy Dilution Wall** — adding 1,536 low-relevance blocks dilutes softmax focus calibrated for `128 + 512` entries |

---

## Quick Start & Integration

### Option A: Native `TensorFold` (`0-ULP` `DSpark` Speculative Decoding + 1-Hop WC P2P Triton `Top-nσ`)

Apply the 3-commit patch series in [`tensorfold/patches/`](tensorfold/patches/) (or drop in [`tensorfold/iq_boost.py`](tensorfold/iq_boost.py)) and launch with:

```bash
export TF_DSV41_SOFT_LAND_RESERVE=1920
export TF_DSV41_OVERTHINK_GUARD=1
export TF_DSV41_ANSWER_TEMP=0.10
export TF_DSV41_TOP_NSIGMA=2.8
```

### Option B: `vLLM` / `SGLang` / HuggingFace `transformers` (`pip install -e .`)

```python
from dsv41_iq import boundary_sets_for_tokenizer
from dsv41_iq.integrations import DSV41IQLogitsProcessor

boundary_ids, nl_ids = boundary_sets_for_tokenizer(tokenizer)
nl_tok = tokenizer.encode("\n", add_special_tokens=False)[-1]

proc = DSV41IQLogitsProcessor(
    max_tokens=32768,
    base_temperature=1.0,
    answer_temp=0.10,
    top_nsigma=2.8,
    soft_land_reserve=1920,
    overthink_guard=True,
    close_tokens=(nl_tok, 128822, nl_tok),
    close_after_nl=(128822, nl_tok),
    boundary_ids=boundary_ids,
    nl_ids=nl_ids,
)
# Pass `logits_processors=[proc]` in vLLM SamplingParams or HuggingFace model.generate(...)
```

### Option C: Zero-Patch Client Wrapper for Any OpenAI-Compatible Endpoint

Works against any unmodified server supporting prefix caching (`vLLM`, `SGLang`, `TensorFold`, `llama.cpp`):

```python
from dsv41_iq.proxy import complete_with_iq_boost

res = complete_with_iq_boost(
    base_url="http://127.0.0.1:8000",
    model="DeepSeek-V4.1-Flash-1017",
    messages=[{"role": "user", "content": "Solve this competitive programming problem in Python..."}],
    max_tokens=32768,
    think_temperature=1.0,
    answer_temperature=0.10,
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
