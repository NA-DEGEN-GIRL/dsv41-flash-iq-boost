# Native TensorFold Integration (`v0.2.0` — `0-ULP` Speculative & Packed-Prefill Synchronized)

This directory contains the native CUDA/Triton + 1-hop WC P2P implementation for **TensorFold** ([`iq_boost.py`](iq_boost.py)) and the 7-commit patch series ([`patches/0001-*.patch`](patches/) .. [`patches/0007-*.patch`](patches/)).

Unlike external logit processors, the native TensorFold integration:
1. Preserves **100% `0-ULP` bit-exact equivalence** (`DSpark == Serial`, `FILL_PACK == Solo` via `PromptFill(..., in_multi=True)`, and `0-ULP` untouched natural stops / `thinking=False` chat at every temperature).
2. Runs **Two-Stage Summarizing `SoftLandGate`** (Stage-1 wrap-up cue inside `<think>` ~512–640 tokens before Stage-2 boundary-aligned `</think>` fallback + premature-`EOS` intercept) with **`max_tokens`-adaptive answer reserve** (`2,560 @ 16K`, `4,096 @ 24K–32K`, `6,144 @ >=48K`).
3. Runs **Prompt-Decontaminated 20-Gram `OverthinkLoopGuard`** (`loop_pivot=1`) + **Terminal Verbatim-Only DSML-Safe `AnswerLoopGuard`** (`terminal=True`, exempting 256-element `0x00`/`0xFF`/`0.0f`/`None`/`null`/`0u8`/`False` LUTs, wide tables, and `<｜DSML｜` tool calls).
4. Hides internal Stage-1 / Loop-Pivot directives from user-facing `reasoning_content` with strict line-anchored SSE prefix monotonicity.
5. Supports **per-request JSON / `extra_body` overrides** (`iq_boost: false`, `soft_land_reserve`, `answer_temperature`, `top_nsigma_think`, `deepconf_n`) with strict input validation (`HTTP 400` on invalid types/ranges) and dynamic per-lane `IQ_LANE` (`op 19`) rank synchronization.

## Recommended Production Environment Variables (`v0.2.0` `gate_only` Default)

Empirical single-factor ablation and `2,640` fixed-`<think>` resamples (`results/audit_v02_summary.json`) proved that global `TF_DSV41_ANSWER_TEMP=0.10` and `TF_DSV41_TOP_NSIGMA=2.8` add **`0.00%p`** accuracy (`93.33%` across all 6 arms, `p = 1.000`) while reducing creative/roleplay lexical diversity (`distinct-3 -2.11%p`). **`v0.2.0` therefore enables only the zero-loss safety-net gates globally** (`+31 / -0` on Official, `+12 / -0` on Uncensored, `0%` diversity loss) and keeps temperature/`Top-nσ`/`DeepConf` strictly opt-in per request:

```bash
# Recommended v0.2.0 production recipe ("gate_only": zero losses, 100% creative diversity preserved)
export TF_DSV41_SOFT_LAND_RESERVE=1920
export TF_DSV41_SOFT_LAND_TWO_STAGE=1
export TF_DSV41_SOFT_LAND_ADAPTIVE=1
export TF_DSV41_OVERTHINK_GUARD=1
export TF_DSV41_LOOP_PIVOT=1
export TF_DSV41_ANSWER_LOOP_GUARD=1
```

## Optional Per-Request Overrides (`/v1/chat/completions` JSON or `extra_body`)

No server-wide `TF_DSV41_TRACK_CONF=1` env var is required in `v0.2.0` — passing `"deepconf_n": 4` automatically enables confidence tracking only for that request's lanes:

```json
{
  "model": "DeepSeek-V4.1-Flash-1017",
  "messages": [{"role": "user", "content": "..."}],
  "extra_body": {
    "deepconf_n": 4,
    "answer_temperature": 0.1,
    "top_nsigma_think": 2.8
  }
}
```

Pass `"iq_boost": false` on any request to bypass all gates and overrides (`0-ULP` stock behavior).
