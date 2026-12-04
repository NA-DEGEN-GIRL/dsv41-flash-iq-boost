# Native TensorFold Integration (`0-ULP` Speculative-Decoding Synchronized)

This directory contains the native CUDA/Triton + 1-hop WC P2P implementation for **TensorFold** (`src/tensorfold/families/deepseek_v41/cuda/iq_boost.py`) and the 3-commit patch series (`patches/0001-*.patch` .. `0003-*.patch`).

Unlike external logit processors, the native TensorFold path synchronizes **both** target verification (`sample_parts`, `PromptFill.finish`, `_fill_pack`) **and** `DSpark` multi-token speculative drafting (`MultiDecoder._draft`), increasing `DSpark` draft acceptance (`77.28% -> 77.74%–78.02%`) while preserving **100% `0-ULP` bit-exact equivalence** (`DSpark == Serial`) and leaving `thinking=False` chat completely untouched.

## Recommended Production Environment Variables

```bash
# Boundary-aligned </think> soft-landing + 16-gram overthink rumination escape
export TF_DSV41_SOFT_LAND_RESERVE=1920
export TF_DSV41_OVERTHINK_GUARD=1

# Phase-split decoding (T_think = request temp, T_answer = 0.10 after </think>) + Top-2.8*sigma tail mask
export TF_DSV41_ANSWER_TEMP=0.10
export TF_DSV41_TOP_NSIGMA=2.8

# Keep per-step confidence gather off during normal N=1 serving (zero c=1 latency overhead)
export TF_DSV41_TRACK_CONF=0
export TF_DSV41_DEEPCONF_N=1
```

## Optional Per-Request `DeepConf` (`N=4`) Consensus Mode

To enable parallel confidence-weighted consensus + online straggler pruning + Python AST syntax filtering on peak-difficulty math/algorithm queries:

```bash
export TF_DSV41_TRACK_CONF=1
```

Then pass `"deepconf_n": 4` in the `/v1/chat/completions` JSON request body on non-streaming reasoning calls.
