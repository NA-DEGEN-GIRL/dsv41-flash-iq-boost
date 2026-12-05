"""Inference-time intelligence boosters for DeepSeek-V4.1-Flash (toggleable via TF_DSV41_* env vars, default off).

Five orthogonal, training-free decoding and sparse-attention mechanisms:
1. SoftLandGate + OverthinkLoopGuard (TF_DSV41_SOFT_LAND_RESERVE, TF_DSV41_OVERTHINK_GUARD):
   Boundary-aligned </think> soft-landing before max_tokens + short/long/16-gram rumination loop escape.
2. Phase-Split Decoding + Top-n*sigma Logit Filtering (TF_DSV41_ANSWER_TEMP, TF_DSV41_TOP_NSIGMA):
   Exploratory <think> sampling -> sharp post-</think> answer decoding, plus full-vocab Gaussian tail noise masking.
3. Selective High-Entropy Soft Thinking (TF_DSV41_SOFT_THINK_K, TF_DSV41_SOFT_THINK_MAXP):
   Continuous probability-weighted concept mixtures inside <think> when top-1 probability < max_p, CUDA-graph safe.
4. CSA2 Sparse Attention Horizon Expansion (TF_DSV41_INDEX_TOPK):
   Inference-time expansion of lightning indexer top-k (512 -> 1024/2048/4096) within candidate_topk_blocks.
5. Engine-Native DeepConf (TF_DSV41_TRACK_CONF, TF_DSV41_DEEPCONF_N, TF_DSV41_DEEPCONF_PRUNE):
   Exact TP-sharded per-token logprob group/tail confidence tracking, online straggler pruning, and weighted consensus.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, replace
import functools
import math
import os
import re
from typing import Any, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from tensorfold.engine.exact_sampling import Sampling

# DeepSeek-V4.1-Flash-1017 canonical special token IDs (guarded by vocab_size > DSV41_THINK_CLOSE_ID)
DSV41_ASST_ID = 128804          # <｜Assistant｜>
DSV41_THINK_OPEN_ID = 128821    # <think>
DSV41_THINK_CLOSE_ID = 128822   # </think>
DSV41_DSML_ID = 128825          # ｜DSML｜

INDEX_TOPK_ENV = "TF_DSV41_INDEX_TOPK"
SOFT_LAND_ENV = "TF_DSV41_SOFT_LAND_RESERVE"
SOFT_LAND_TWO_STAGE_ENV = "TF_DSV41_SOFT_LAND_TWO_STAGE"
SOFT_LAND_ADAPTIVE_ENV = "TF_DSV41_SOFT_LAND_ADAPTIVE"
OVERTHINK_ENV = "TF_DSV41_OVERTHINK_GUARD"
LOOP_PIVOT_ENV = "TF_DSV41_LOOP_PIVOT"
LOOP_V17_COMPAT_ENV = "TF_DSV41_LOOP_V17_COMPAT"
ANSWER_LOOP_GUARD_ENV = "TF_DSV41_ANSWER_LOOP_GUARD"
ANSWER_TEMP_ENV = "TF_DSV41_ANSWER_TEMP"
TOP_NSIGMA_ENV = "TF_DSV41_TOP_NSIGMA"
TOP_NSIGMA_THINK_ENV = "TF_DSV41_TOP_NSIGMA_THINK"
TOP_NSIGMA_ANS_ENV = "TF_DSV41_TOP_NSIGMA_ANS"
SOFT_THINK_K_ENV = "TF_DSV41_SOFT_THINK_K"
SOFT_THINK_MAXP_ENV = "TF_DSV41_SOFT_THINK_MAXP"
TRACK_CONF_ENV = "TF_DSV41_TRACK_CONF"
DEEPCONF_N_ENV = "TF_DSV41_DEEPCONF_N"
DEEPCONF_PRUNE_ENV = "TF_DSV41_DEEPCONF_PRUNE"

# Stage-1 wrap-up / pivot cues inside <think> (deliberately contain NO <think> or </think> special tokens)
SOFT_LAND_WARN_TEXT = (
    "\n\n[Thinking budget nearly reached — summarize the key result in 2-3 short sentences, "
    "emit the closing think tag immediately, and then write the complete final answer in the response.]\n"
)
SOFT_LAND_WARN_AFTER_NL_TEXT = SOFT_LAND_WARN_TEXT[1:]

LOOP_PIVOT_TEXT = (
    "\n\n[Loop detected — stop repeating the previous check, summarize your best conclusion in 2-3 short sentences, "
    "emit the closing think tag immediately, and then write the final answer in the response.]\n"
)
LOOP_PIVOT_AFTER_NL_TEXT = LOOP_PIVOT_TEXT[1:]

_BRACKET_THINK_CUES = (
    SOFT_LAND_WARN_TEXT.lstrip("\n"),
    LOOP_PIVOT_TEXT.lstrip("\n"),
)
_NL_BRACKET_THINK_CUES = tuple("\n" + c for c in _BRACKET_THINK_CUES)

_LITERAL_ELEM_RE = re.compile(
    r"^(?:[xXbBoOfFdDuUlL]|0?[xXbBoO][0-9a-fA-F_]+|[0-9]+[a-fA-F0-9_]*|[a-fA-F]{2}"
    r"|[uUiIfF](?:8|16|32|64|128)|[uU]?[lL]{1,2}"
    r"|[\s,\[\(\{]*(?:None|null|true|false|True|False|NaN|nan)[\s,;\:\]\)\}]*)$"
)


def visible_reasoning_without_cues(reasoning: str, finished: bool = True) -> str:
    """Strip engine-injected Stage-1 / Loop-Pivot bracketed directives from user-visible ``reasoning_content`` while
    preserving strict prefix monotonicity across streaming SSE chunks (line-anchored on ``\\n[`` or start-of-string)."""
    if not reasoning or "[" not in reasoning:
        return reasoning
    out = reasoning
    changed = True
    while changed:
        changed = False
        for nl_cue in _NL_BRACKET_THINK_CUES:
            if nl_cue in out:
                out = out.replace(nl_cue, "\n")
                changed = True
        for cue in _BRACKET_THINK_CUES:
            if out.startswith(cue):
                out = out[len(cue):]
                changed = True
    if not finished:
        line_start = out.rfind("\n") + 1
        last_line = out[line_start:]
        if last_line and any(cue.startswith(last_line) for cue in _BRACKET_THINK_CUES):
            out = out[:line_start]
    return out


# -- 0. Configuration, Per-Request Overrides & Rank Agreement ----------------------------------------------------------


@dataclass(frozen=True)
class IQConfig:
    index_topk: int = 0                 # 0: checkpoint default (512); else 512, 1024, 2048, 4096
    soft_land_reserve: int = 0          # 0: off; >0: base tokens reserved for post-</think> answer
    soft_land_two_stage: bool = True    # True: Stage-1 wrap-up cue ~512-640 tok before Stage-2 </think>
    soft_land_adaptive: bool = True     # True: scale reserve up to 2560/4096/6144/8192 at 16k/24k-32k/48k-64k/128k max_tokens
    overthink_guard: bool = False       # True: OverthinkLoopGuard active on open <think>
    loop_pivot: bool = True             # True: Stage-1 loop pivot + summary window before Stage-2 </think>
    loop_v17_compat: bool = False       # True: legacy vprod17 16-gram thresholds without prompt n-gram exclusion
    answer_loop_guard: bool = False     # True: post-</think> AnswerLoopGuard cuts degenerate answer loops with EOS
    answer_temp: float | None = None    # None: off; >=0.0: post-</think> temperature when had_think
    top_nsigma: float = 0.0             # 0.0: off; >0.0: default full-vocab max - n_sigma * std filter
    top_nsigma_think: float | None = None  # Optional phase-specific override inside <think>
    top_nsigma_ans: float | None = None    # Optional phase-specific override after </think>
    soft_think_k: int = 0               # 0: off; 2..16: continuous top-K concept mixture inside <think>
    soft_think_maxp: float = 0.75       # p_1 threshold below which <think> steps inject soft mixture
    track_conf: bool = False            # True: compute exact chosen-token logprobs & ConfTracker per lane
    deepconf_n: int = 1                 # 1: off; 2..16: parallel confidence-guided tracks on non-stream reasoning
    deepconf_prune: bool = True         # True: early-prune low-confidence/runaway stragglers once consensus forms

    @property
    def eff_nsigma_think(self) -> float:
        v = self.top_nsigma if self.top_nsigma_think is None else self.top_nsigma_think
        return float(v) if v > 0.0 else 0.0

    @property
    def eff_nsigma_ans(self) -> float:
        v = self.top_nsigma if self.top_nsigma_ans is None else self.top_nsigma_ans
        return float(v) if v > 0.0 else 0.0

    @property
    def any_decode_mod(self) -> bool:
        return (self.answer_temp is not None or self.eff_nsigma_think > 0.0 or self.eff_nsigma_ans > 0.0
                or self.soft_think_k >= 2 or self.track_conf)

    def settings_code(self) -> int:
        """Deterministic rank-agreement integer (0 when all rank-lockstep features are off)."""
        at_code = 0 if self.answer_temp is None else (round(self.answer_temp * 1000) + 1)
        nst_code = round(self.eff_nsigma_think * 1000) if self.eff_nsigma_think > 0.0 else 0
        nsa_code = round(self.eff_nsigma_ans * 1000) if self.eff_nsigma_ans > 0.0 else 0
        sk_code = self.soft_think_k if self.soft_think_k >= 2 else 0
        mp_code = round(self.soft_think_maxp * 1000) if sk_code else 0
        tc_code = int(self.track_conf)
        tk_code = self.index_topk // 64 if self.index_topk > 0 else 0
        # Pack cleanly into a 31-bit signed int32 safe for protocol.gather_ints
        if not (at_code or nst_code or nsa_code or sk_code or tc_code or tk_code):
            return 0
        h = (tk_code & 0x7F)
        h ^= ((at_code & 0x1FFF) << 7)
        h ^= ((nst_code & 0x3FFF) << 16)
        h ^= ((nsa_code & 0x3FFF) * 2246822519)
        h ^= ((sk_code & 0x1F) << 2) * 2654435761
        h ^= ((mp_code & 0x3FF) * 40503)
        h ^= (tc_code << 30)
        return int(h & 0x7FFFFFFF) or 1

    @staticmethod
    def _parse_bool_env(name: str, default: str) -> bool:
        raw = os.environ.get(name, "").strip() or default
        if raw not in ("0", "1"):
            raise ValueError(f"{name}: 0 or 1, not {raw!r}")
        return raw == "1"

    @staticmethod
    def _parse_nsigma_env(name: str) -> float | None:
        raw = os.environ.get(name, "").strip()
        if raw == "":
            return None
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f"{name}: float >= 0.0, not {raw!r}") from None
        if val != 0.0 and not 0.5 <= val <= 12.0:
            raise ValueError(f"{name}: 0 or 0.5..12.0, not {val}")
        return val

    @classmethod
    def from_env(cls) -> "IQConfig":
        raw_tk = os.environ.get(INDEX_TOPK_ENV, "").strip()
        index_topk = 0
        if raw_tk:
            if not raw_tk.isdecimal():
                raise ValueError(f"{INDEX_TOPK_ENV}: integer 0 or power-of-two >= 64, not {raw_tk!r}")
            index_topk = int(raw_tk)
            if index_topk != 0 and (index_topk < 64 or (index_topk & (index_topk - 1)) != 0 or index_topk > 8192):
                raise ValueError(f"{INDEX_TOPK_ENV}: 0 or power-of-two in 64..8192, not {index_topk}")

        raw_sl = os.environ.get(SOFT_LAND_ENV, "").strip()
        soft_land = 0
        if raw_sl:
            if not raw_sl.isdecimal():
                raise ValueError(f"{SOFT_LAND_ENV}: non-negative integer, not {raw_sl!r}")
            soft_land = int(raw_sl)

        soft_land_two_stage = cls._parse_bool_env(SOFT_LAND_TWO_STAGE_ENV, "1")
        soft_land_adaptive = cls._parse_bool_env(SOFT_LAND_ADAPTIVE_ENV, "1")
        overthink = cls._parse_bool_env(OVERTHINK_ENV, "0")
        loop_pivot = cls._parse_bool_env(LOOP_PIVOT_ENV, "1")
        loop_v17_compat = cls._parse_bool_env(LOOP_V17_COMPAT_ENV, "0")
        answer_loop_guard = cls._parse_bool_env(ANSWER_LOOP_GUARD_ENV, "0")

        raw_at = os.environ.get(ANSWER_TEMP_ENV, "").strip()
        answer_temp: float | None = None
        if raw_at != "":
            try:
                answer_temp = float(raw_at)
            except ValueError:
                raise ValueError(f"{ANSWER_TEMP_ENV}: float >= 0.0, not {raw_at!r}") from None
            if not 0.0 <= answer_temp <= 5.0:
                raise ValueError(f"{ANSWER_TEMP_ENV}: 0.0 to 5.0, not {answer_temp}")

        ns_base = cls._parse_nsigma_env(TOP_NSIGMA_ENV)
        top_nsigma = 0.0 if ns_base is None else ns_base
        top_nsigma_think = cls._parse_nsigma_env(TOP_NSIGMA_THINK_ENV)
        top_nsigma_ans = cls._parse_nsigma_env(TOP_NSIGMA_ANS_ENV)

        raw_sk = os.environ.get(SOFT_THINK_K_ENV, "").strip()
        soft_k = 0
        if raw_sk:
            if not raw_sk.isdecimal():
                raise ValueError(f"{SOFT_THINK_K_ENV}: integer 0 or 2..16, not {raw_sk!r}")
            soft_k = int(raw_sk)
            if soft_k != 0 and not 2 <= soft_k <= 16:
                raise ValueError(f"{SOFT_THINK_K_ENV}: 0 or 2..16, not {soft_k}")

        raw_mp = os.environ.get(SOFT_THINK_MAXP_ENV, "").strip()
        soft_maxp = 0.75
        if raw_mp:
            try:
                soft_maxp = float(raw_mp)
            except ValueError:
                raise ValueError(f"{SOFT_THINK_MAXP_ENV}: float in (0.05, 0.99], not {raw_mp!r}") from None
            if not 0.05 < soft_maxp <= 0.99:
                raise ValueError(f"{SOFT_THINK_MAXP_ENV}: (0.05, 0.99], not {soft_maxp}")

        raw_dn = os.environ.get(DEEPCONF_N_ENV, "").strip()
        deepconf_n = 1
        if raw_dn:
            if not raw_dn.isdecimal():
                raise ValueError(f"{DEEPCONF_N_ENV}: integer 1..16, not {raw_dn!r}")
            deepconf_n = int(raw_dn)
            if not 1 <= deepconf_n <= 16:
                raise ValueError(f"{DEEPCONF_N_ENV}: 1..16, not {deepconf_n}")

        raw_tc = os.environ.get(TRACK_CONF_ENV, "").strip()
        if raw_tc and raw_tc not in ("0", "1"):
            raise ValueError(f"{TRACK_CONF_ENV}: 0 or 1, not {raw_tc!r}")
        track_conf = (raw_tc == "1") or (deepconf_n > 1)

        deepconf_prune = cls._parse_bool_env(DEEPCONF_PRUNE_ENV, "1")

        return cls(
            index_topk=index_topk,
            soft_land_reserve=soft_land,
            soft_land_two_stage=soft_land_two_stage,
            soft_land_adaptive=soft_land_adaptive,
            overthink_guard=overthink,
            loop_pivot=loop_pivot,
            loop_v17_compat=loop_v17_compat,
            answer_loop_guard=answer_loop_guard,
            answer_temp=answer_temp,
            top_nsigma=top_nsigma,
            top_nsigma_think=top_nsigma_think,
            top_nsigma_ans=top_nsigma_ans,
            soft_think_k=soft_k,
            soft_think_maxp=soft_maxp,
            track_conf=track_conf,
            deepconf_n=deepconf_n,
            deepconf_prune=deepconf_prune,
        )


_IQ_LANE_TC_BIT = 1 << 20


@dataclass(frozen=True)
class RequestIQSpec:
    """Resolved per-request gate & decode settings (merged from server ``IQConfig`` + request body overrides)."""

    soft_land_reserve: int
    soft_land_two_stage: bool
    soft_land_adaptive: bool
    overthink_guard: bool
    loop_pivot: bool
    loop_v17_compat: bool
    answer_loop_guard: bool
    answer_temp: float | None
    nsigma_think: float
    nsigma_ans: float
    deepconf_n: int
    track_conf: bool
    iq_lane: tuple[float | None, float, float, bool] | None


def pack_iq_lane(
    ans_temp: float | None,
    nsigma_think: float,
    nsigma_ans: float,
    track_conf: bool = False,
) -> list[int]:
    """Pack per-lane ``(ans_temp, nsigma_think, nsigma_ans, track_conf)`` into 3 signed int32 words for ``IQ_LANE``."""
    if ans_temp is None:
        w0 = -1
    else:
        at = float(ans_temp)
        if not math.isfinite(at) or not 0.0 <= at <= 5.0:
            raise ValueError(f"answer_temp out of range [0.0, 5.0]: {ans_temp!r}")
        w0 = round(at * 10000)
    nst = float(nsigma_think)
    nsa = float(nsigma_ans)
    if not math.isfinite(nst) or not 0.0 <= nst <= 12.0:
        raise ValueError(f"nsigma_think out of range [0.0, 12.0]: {nsigma_think!r}")
    if not math.isfinite(nsa) or not 0.0 <= nsa <= 12.0:
        raise ValueError(f"nsigma_ans out of range [0.0, 12.0]: {nsigma_ans!r}")
    w1 = round(nst * 10000) if nst > 0.0 else 0
    w2 = (round(nsa * 10000) if nsa > 0.0 else 0) | (_IQ_LANE_TC_BIT if track_conf else 0)
    return [int(w0), int(w1), int(w2)]


def unpack_iq_lane(words: Sequence[int]) -> tuple[float | None, float, float, bool]:
    """Unpack 3 int32 words from ``IQ_LANE`` op into ``(ans_temp, nsigma_think, nsigma_ans, track_conf)``."""
    w0, w1, w2_raw = int(words[0]), int(words[1]), int(words[2])
    tc = bool(w2_raw & _IQ_LANE_TC_BIT)
    w2 = w2_raw & (_IQ_LANE_TC_BIT - 1)
    ans_temp = None if w0 < 0 else (w0 / 10000.0)
    return ans_temp, max(0.0, w1 / 10000.0), max(0.0, w2 / 10000.0), tc


def effective_lane_iq(
    iq_cfg: IQConfig | None,
    lane_iq: Sequence[Any] | None,
) -> tuple[float | None, float, float]:
    """Effective ``(answer_temp, nsigma_think, nsigma_ans)`` for a lane."""
    if lane_iq is not None:
        return lane_iq[0], float(lane_iq[1]), float(lane_iq[2])
    if iq_cfg is None:
        return None, 0.0, 0.0
    return iq_cfg.answer_temp, iq_cfg.eff_nsigma_think, iq_cfg.eff_nsigma_ans


def _req_lookup(body: dict[str, Any], eb: dict[str, Any], *names: str) -> tuple[bool, Any]:
    for name in names:
        if name in body:
            return True, body[name]
        if name in eb:
            return True, eb[name]
    return False, None


def _parse_req_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "on"):
            return True
        if s in ("0", "false", "off"):
            return False
    raise ValueError(f"{name} must be a boolean, 0/1, or 'true'/'false', got {val!r}")


def _parse_req_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got boolean {val!r}")
    if isinstance(val, int):
        iv = val
    elif isinstance(val, str) and val.strip().lstrip("+-").isdigit():
        iv = int(val.strip())
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        iv = int(val)
    else:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {val!r}")
    if not lo <= iv <= hi:
        raise ValueError(f"{name} must lie in [{lo}, {hi}], got {iv}")
    return iv


def _parse_req_float(val: Any, name: str, lo: float, hi: float, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if allow_zero and fv == 0.0:
        return 0.0
    if not lo <= fv <= hi:
        rng = f"0 or [{lo}, {hi}]" if allow_zero else f"[{lo}, {hi}]"
        raise ValueError(f"{name} must lie in {rng}, got {fv}")
    return fv


def resolve_request_iq(body: dict[str, Any], iq_cfg: IQConfig, default_temp: float = 1.0) -> RequestIQSpec:
    """Resolve & strictly validate per-request IQ gates and decode lane overrides from ``body`` / ``extra_body``.
    - ``iq_boost: false`` cleanly turns off all gates and decode-side overrides for this request.
    - Explicit non-default caller ``temperature`` (e.g. creative ``0.8`` or low-T ``0.2``) is never overwritten by
      server-wide ``TF_DSV41_ANSWER_TEMP`` unless the request explicitly sets ``answer_temperature``."""
    eb = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}

    def _lane_differs(
        at: float | None, nst: float, nsa: float, tc: bool
    ) -> tuple[float | None, float, float, bool] | None:
        cur_tuple = (
            None if at is None else round(float(at), 4),
            round(float(nst), 4),
            round(float(nsa), 4),
            bool(tc),
        )
        env_tuple = (
            None if iq_cfg.answer_temp is None else round(float(iq_cfg.answer_temp), 4),
            round(float(iq_cfg.eff_nsigma_think), 4),
            round(float(iq_cfg.eff_nsigma_ans), 4),
            bool(iq_cfg.track_conf),
        )
        return None if cur_tuple == env_tuple else cur_tuple

    has_dn, dn_val = _req_lookup(body, eb, "deepconf_n")
    req_deepconf_n = (
        _parse_req_int(dn_val, "deepconf_n", 1, 16)
        if (has_dn and dn_val is not None)
        else iq_cfg.deepconf_n
    )

    has_master, master_val = _req_lookup(body, eb, "iq_boost")
    if has_master and master_val is not None:
        master_on = _parse_req_bool(master_val, "iq_boost")
        if not master_on:
            return RequestIQSpec(
                soft_land_reserve=0,
                soft_land_two_stage=False,
                soft_land_adaptive=False,
                overthink_guard=False,
                loop_pivot=False,
                loop_v17_compat=False,
                answer_loop_guard=False,
                answer_temp=None,
                nsigma_think=0.0,
                nsigma_ans=0.0,
                deepconf_n=1,
                track_conf=False,
                iq_lane=_lane_differs(None, 0.0, 0.0, False),
            )

    has_sl, sl_val = _req_lookup(body, eb, "soft_land_reserve")
    sl_reserve = (
        _parse_req_int(sl_val, "soft_land_reserve", 0, 1_048_576)
        if (has_sl and sl_val is not None)
        else iq_cfg.soft_land_reserve
    )

    has_ts, ts_val = _req_lookup(body, eb, "soft_land_two_stage")
    sl_two_stage = (
        _parse_req_bool(ts_val, "soft_land_two_stage")
        if (has_ts and ts_val is not None)
        else iq_cfg.soft_land_two_stage
    )

    has_ad, ad_val = _req_lookup(body, eb, "soft_land_adaptive")
    sl_adaptive = (
        _parse_req_bool(ad_val, "soft_land_adaptive")
        if (has_ad and ad_val is not None)
        else iq_cfg.soft_land_adaptive
    )

    has_og, og_val = _req_lookup(body, eb, "overthink_guard")
    overthink = (
        _parse_req_bool(og_val, "overthink_guard")
        if (has_og and og_val is not None)
        else iq_cfg.overthink_guard
    )

    has_lp, lp_val = _req_lookup(body, eb, "loop_pivot")
    loop_pivot = (
        _parse_req_bool(lp_val, "loop_pivot")
        if (has_lp and lp_val is not None)
        else iq_cfg.loop_pivot
    )

    has_v17, v17_val = _req_lookup(body, eb, "loop_v17_compat")
    loop_v17 = (
        _parse_req_bool(v17_val, "loop_v17_compat")
        if (has_v17 and v17_val is not None)
        else iq_cfg.loop_v17_compat
    )

    has_alg, alg_val = _req_lookup(body, eb, "answer_loop_guard")
    ans_loop = (
        _parse_req_bool(alg_val, "answer_loop_guard")
        if (has_alg and alg_val is not None)
        else iq_cfg.answer_loop_guard
    )

    has_at, at_val = _req_lookup(body, eb, "answer_temperature", "answer_temp")
    if has_at:
        if at_val is None or (
            isinstance(at_val, (int, float))
            and not isinstance(at_val, bool)
            and math.isfinite(float(at_val))
            and float(at_val) < 0.0
        ):
            ans_temp = None
        else:
            ans_temp = _parse_req_float(at_val, "answer_temperature", 0.0, 5.0)
    else:
        raw_req_temp = body.get("temperature")
        if raw_req_temp is not None:
            if isinstance(raw_req_temp, bool):
                raise ValueError("temperature must be a number, got bool")
            rt = float(raw_req_temp)
            ans_temp = None if (math.isfinite(rt) and abs(rt - float(default_temp)) > 1e-6) else iq_cfg.answer_temp
        else:
            ans_temp = iq_cfg.answer_temp

    ns_t = iq_cfg.eff_nsigma_think
    ns_a = iq_cfg.eff_nsigma_ans
    has_ns, ns_val = _req_lookup(body, eb, "top_nsigma")
    if has_ns:
        v = 0.0 if ns_val is None else _parse_req_float(ns_val, "top_nsigma", 0.5, 12.0, allow_zero=True)
        ns_t, ns_a = v, v
    has_nst, nst_val = _req_lookup(body, eb, "top_nsigma_think")
    if has_nst:
        ns_t = 0.0 if nst_val is None else _parse_req_float(nst_val, "top_nsigma_think", 0.5, 12.0, allow_zero=True)
    has_nsa, nsa_val = _req_lookup(body, eb, "top_nsigma_ans")
    if has_nsa:
        ns_a = 0.0 if nsa_val is None else _parse_req_float(nsa_val, "top_nsigma_ans", 0.5, 12.0, allow_zero=True)

    eff_tc = bool(iq_cfg.track_conf or req_deepconf_n > 1)
    return RequestIQSpec(
        soft_land_reserve=sl_reserve,
        soft_land_two_stage=sl_two_stage,
        soft_land_adaptive=sl_adaptive,
        overthink_guard=overthink,
        loop_pivot=loop_pivot,
        loop_v17_compat=loop_v17,
        answer_loop_guard=ans_loop,
        answer_temp=ans_temp,
        nsigma_think=ns_t,
        nsigma_ans=ns_a,
        deepconf_n=req_deepconf_n,
        track_conf=eff_tc,
        iq_lane=_lane_differs(ans_temp, ns_t, ns_a, eff_tc),
    )


def index_topk_override(default_topk: int, cand_blocks: int, cand_block_size: int) -> tuple[int, int]:
    """Apply TF_DSV41_INDEX_TOPK override to (index_topk, candidate_topk_blocks)."""
    cfg = IQConfig.from_env()
    if cfg.index_topk <= 0:
        return default_topk, cand_blocks
    new_k = cfg.index_topk
    # Ensure candidate_topk_blocks * block - (block - 1) >= new_k when candidate pre-filtering is used
    if cand_blocks > 0 and cand_block_size > 0:
        min_blocks = (new_k + cand_block_size - 1 + cand_block_size - 1) // cand_block_size
        if cand_blocks < min_blocks:
            # Round up to next power of 2
            p2 = 1
            while p2 < min_blocks:
                p2 <<= 1
            cand_blocks = p2
    return new_k, cand_blocks


# -- 1. SoftLandGate & OverthinkLoopGuard ------------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def _cached_token_sets(
    vocab_size: int, tok_obj_id: int, tok_ref: Any
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Compute (boundary_token_ids, newline_ending_token_ids, non_alphabetic_token_ids) once per tokenizer instance."""
    boundary: set[int] = set()
    nl_end: set[int] = set()
    non_alpha: set[int] = set()
    decode = tok_ref.decode
    limit = min(int(vocab_size), 131072)
    for base in range(0, limit, 512):
        hi = min(limit, base + 512)
        for tid in range(base, hi):
            try:
                s = decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            if not s:
                continue
            if s.endswith("\n"):
                boundary.add(tid)
                nl_end.add(tid)
            elif s.endswith((". ", "? ", "! ", "。\n", "। ")):
                boundary.add(tid)
            if not any(ch.isalpha() for ch in s) or _LITERAL_ELEM_RE.match(s) is not None:
                non_alpha.add(tid)
    return frozenset(boundary), frozenset(nl_end), frozenset(non_alpha)


def boundary_sets_for_tokenizer(tok: Any) -> tuple[frozenset[int], frozenset[int]]:
    get_vocab_size = getattr(tok, "get_vocab_size", None)
    vsize = int(get_vocab_size()) if callable(get_vocab_size) else 129280
    b_ids, nl_ids, _ = _cached_token_sets(vsize, id(tok), tok)
    return b_ids, nl_ids


def non_alpha_ids_for_tokenizer(tok: Any) -> frozenset[int]:
    get_vocab_size = getattr(tok, "get_vocab_size", None)
    vsize = int(get_vocab_size()) if callable(get_vocab_size) else 129280
    _, _, na_ids = _cached_token_sets(vsize, id(tok), tok)
    return na_ids


def adaptive_reserve_for(
    base_reserve: int,
    max_tokens: int,
    *,
    adaptive: bool = False,
    min_max_tokens: int = 2048,
) -> int:
    """Compute effective post-</think> token reserve.
    When ``adaptive=True``, scales reserve with ``max_tokens`` so long code/derivation tasks at 24k-128k+ budgets
    never truncate mid-function after landing (2560 @ 16k, 4096 @ 24k-32k, 6144 @ 48k-64k, 8192 @ >=96k, capped at max_tokens // 3)."""
    mt = int(max_tokens)
    br = int(base_reserve)
    if br <= 0 or mt < int(min_max_tokens):
        return 0
    if not adaptive:
        return min(br, mt // 3)
    if mt >= 98304:
        target = max(br, 8192)
    elif mt >= 49152:
        target = max(br, 6144)
    elif mt >= 24576:
        target = max(br, 4096)
    elif mt >= 16384:
        target = max(br, 2560)
    else:
        target = br
    return min(target, mt // 3)


def _hash_prompt_ngrams(prompt_ids: Sequence[int], gram: int) -> frozenset[int]:
    """Hash all ``gram``-grams occurring in ``prompt_ids`` so quoting prompt entities (IUPAC names, identifiers,
    option strings) inside <think> never false-triggers rumination detection."""
    n = len(prompt_ids)
    if n < gram or gram <= 0:
        return frozenset()
    pts = [int(t) for t in prompt_ids]
    return frozenset(hash(tuple(pts[i:i + gram])) for i in range(n - gram + 1))


class SoftLandGate:
    """Gracefully lands an open <think> block before ``max_tokens`` runs out:
    - Single-stage (``two_stage=False`` or ``max_tokens < 6144``): closes ``</think>`` at a sentence/newline boundary
      inside ``[soft_start, hard_cut]``.
    - Two-stage summarizing landing (``two_stage=True`` and ``warn`` provided): ~512-640 tokens before ``hard_cut``,
      injects an in-think wrap-up cue (containing NO ``</think>`` token) so the model consolidates its derivation and
      closes ``</think>`` naturally; Stage 2 only closes ``</think>`` if still open at ``[soft_start, hard_cut]``.
    Zero effect whenever ``</think>`` closes naturally before the threshold."""

    replay = False
    terminal = False
    gate_kind = "soft_land"

    def __init__(
        self,
        max_tokens: int,
        reserve: int,
        close: Sequence[int],
        close_after_nl: Sequence[int],
        think_end: int,
        boundary_ids: frozenset[int] = frozenset(),
        nl_ids: frozenset[int] = frozenset(),
        ends: Sequence[int] = (),
        min_max_tokens: int = 2048,
        *,
        two_stage: bool = False,
        adaptive: bool = False,
        warn: Sequence[int] | None = None,
        warn_after_nl: Sequence[int] | None = None,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.think_end = int(think_end)
        self.close = [int(t) for t in close]
        self.close_after_nl = [int(t) for t in close_after_nl]
        self.warn = [int(t) for t in warn] if warn else []
        self.warn_after_nl = [int(t) for t in warn_after_nl] if warn_after_nl else self.warn
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.ends = frozenset(int(t) for t in ends)

        self.count = 0
        self.open = True
        self.stage = 0                  # 0: untouched, 1: Stage-1 cue injected, 2: Stage-2 </think> forced
        self.warned = False
        self.fired = False
        self.forced_close = False
        self._expected_stage2_pos = -1
        max_w = max(len(self.warn), len(self.warn_after_nl), 1)
        self._recent_obs: deque[int] = deque(maxlen=max_w)

        self.eff_reserve = adaptive_reserve_for(
            reserve, self.max_tokens, adaptive=adaptive, min_max_tokens=min_max_tokens
        )
        if self.eff_reserve <= 0:
            self.hard_cut = 0
            self.soft_start = 0
            self.use_stage1 = False
            self.stage1_hard = 0
            self.stage1_soft = 0
        else:
            self.hard_cut = max(64, self.max_tokens - self.eff_reserve)
            window = min(192, max(16, self.eff_reserve // 8))
            self.soft_start = max(1, self.hard_cut - window)
            self.use_stage1 = bool(two_stage and self.warn and self.max_tokens >= 6144 and self.hard_cut >= 1536)
            if self.use_stage1:
                wrap_window = min(640, max(384, self.eff_reserve // 6))
                self.stage1_hard = max(256, self.hard_cut - wrap_window)
                self.stage1_soft = max(128, self.stage1_hard - 160)
            else:
                self.stage1_hard = 0
                self.stage1_soft = 0

    def _stage2_pos(self, at: int, fix: Sequence[int]) -> int:
        try:
            off = list(fix).index(self.think_end) + 1
        except ValueError:
            off = len(fix)
        return self.count + at + off

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        if self._expected_stage2_pos <= self.count:
            self._expected_stage2_pos = -1
        if not self.open or self.forced_close or self.hard_cut <= 0:
            return None
        for i, raw in enumerate(tokens):
            tok = int(raw)
            if tok == self.think_end:
                self._expected_stage2_pos = -1
                return None
            pos = self.count + i + 1
            if tok in self.ends:
                # Never allow premature EOS inside open <think> once Stage 1 / soft-landing zone is active:
                # replace EOS with </think>\n\n so the already-derived conclusion is emitted into visible content!
                if self.stage == 1 or (self.stage1_soft > 0 and pos >= self.stage1_soft) or pos >= self.soft_start:
                    self._expected_stage2_pos = self._stage2_pos(i, self.close)
                    return i, list(self.close)
                return None
            if self.use_stage1 and self.stage == 0:
                if pos >= self.stage1_soft and tok in self.boundary_ids:
                    fix = self.warn_after_nl if tok in self.nl_ids else self.warn
                    return i + 1, list(fix)
                if pos >= self.stage1_hard:
                    return i, list(self.warn)
            if pos >= self.soft_start and tok in self.boundary_ids:
                fix = self.close_after_nl if tok in self.nl_ids else self.close
                self._expected_stage2_pos = self._stage2_pos(i + 1, fix)
                return i + 1, list(fix)
            if pos >= self.hard_cut:
                self._expected_stage2_pos = self._stage2_pos(i, self.close)
                return i, list(self.close)
        return None

    def observe(self, token: int) -> None:
        tok = int(token)
        self.count += 1
        pos = self.count
        if not self.open:
            return
        if tok in self.ends:
            self.open = False
            return
        if tok == self.think_end:
            if pos == self._expected_stage2_pos:
                self.stage = 2
                self.fired = True
                self.forced_close = True
            self.open = False
            return
        if self.use_stage1 and self.stage == 0:
            self._recent_obs.append(tok)
            obs_list = list(self._recent_obs)
            if (self.warn and len(obs_list) >= len(self.warn) and obs_list[-len(self.warn):] == self.warn) or (
                self.warn_after_nl
                and len(obs_list) >= len(self.warn_after_nl)
                and obs_list[-len(self.warn_after_nl):] == self.warn_after_nl
            ):
                self.stage = 1
                self.warned = True
                self.fired = True


class OverthinkLoopGuard:
    """Enhanced <think> loop guard catching:
    1. Short verbatim cycles (period 1..12, run >= 192 after 64 warm tokens),
    2. Medium/long verbatim passages (32-gram anchor, period >= 9, verbatim repeat >= max(p, 512)),
    3. Recurring non-prompt 20-gram rumination loops (>= 7 spaced occurrences inside last 2,560 tokens after 4,096
       warm tokens, excluding n-grams copied from ``prompt_ids``, aligned to the next boundary within 32 tokens).
       (``v17_compat=True`` selects legacy vprod17 16-gram / 1,536-warm / 6-hit thresholds without prompt filtering.)
    4. Optional Two-Stage Loop Pivot (``loop_pivot=True``): instead of abruptly forcing ``</think>`` mid-loop, injects
       a pivot-and-summarize cue inside ``<think>`` and grants up to ``pivot_window`` tokens to conclude cleanly."""

    replay = False
    terminal = False

    SHORT_MAX_P = 12
    SHORT_MIN_RUN = 192
    NON_ALPHA_MIN_RUN = 2048
    WARM_TOKENS = 64
    LONG_GRAM = 32
    LONG_MIN_P = 9
    LONG_MIN_REP = 512
    RUM_MIN_GAP = 48
    RUM_WINDOW = 2560
    RUM_ALIGN_MAX = 32

    def __init__(
        self,
        close: Sequence[int],
        think_end: int,
        ends: Sequence[int] = (),
        boundary_ids: frozenset[int] = frozenset(),
        close_after_nl: Sequence[int] | None = None,
        nl_ids: frozenset[int] = frozenset(),
        *,
        non_alpha_ids: frozenset[int] = frozenset(),
        prompt_ids: Sequence[int] = (),
        v17_compat: bool = False,
        loop_pivot: bool = False,
        pivot: Sequence[int] | None = None,
        pivot_after_nl: Sequence[int] | None = None,
        max_tokens: int = 0,
        reserve: int = 0,
        pivot_window: int = 512,
    ) -> None:
        self.close = [int(t) for t in close]
        self.close_after_nl = [int(t) for t in close_after_nl] if close_after_nl is not None else self.close
        self.think_end = int(think_end)
        self.ends = frozenset(int(t) for t in ends)
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.non_alpha_ids = non_alpha_ids

        if v17_compat:
            self.rum_warm = 1536
            self.rum_gram = 16
            self.rum_distinct = 8
            self.rum_hits = 6
            self.prompt_grams: frozenset[int] = frozenset()
        else:
            self.rum_warm = 4096
            self.rum_gram = 20
            self.rum_distinct = 10
            self.rum_hits = 7
            self.prompt_grams = _hash_prompt_ngrams(prompt_ids, self.rum_gram)

        self.loop_pivot = bool(loop_pivot and pivot)
        self.pivot = [int(t) for t in pivot] if pivot else []
        self.pivot_after_nl = [int(t) for t in pivot_after_nl] if pivot_after_nl else self.pivot
        self.max_tokens = int(max_tokens)
        self.reserve = int(reserve)
        self.pivot_window = max(192, int(pivot_window))

        self.open = True
        self.done = False
        self.pivoted = False
        self.pivot_at = 0
        self.pivot_closed = False
        self.period: int | None = None
        self.at = 0
        self.tokens: list[int] = []
        self.runs = [0] * (self.SHORT_MAX_P + 1)
        self.last32: dict[int, int] = {}
        self.prev32: list[int] = []
        self.trail = (0, 0, 0)
        self.rum_occ: dict[int, list[int]] = {}
        self.rum_armed_at = 0
        self.rum_period = 0

    def _can_pivot(self, pos: int) -> bool:
        if not self.loop_pivot or self.pivoted:
            return False
        if self.max_tokens > 0 and (self.max_tokens - pos) < max(1024, self.reserve + self.pivot_window + 128):
            return False
        return True

    @property
    def watching(self) -> bool:
        if not self.open or self.done:
            return False
        if self.pivoted:
            return not self.pivot_closed
        return self.period is None

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        if not self.watching:
            return None
        size = len(self.tokens)
        saved_runs = list(self.runs)
        saved_trail = self.trail
        saved_armed = (self.rum_armed_at, self.rum_period)
        added32: list[tuple[int, int | None]] = []
        added_rum: list[int] = []
        try:
            for i, raw in enumerate(tokens):
                tok = int(raw)
                if tok == self.think_end:
                    return None
                if tok in self.ends:
                    if self.pivoted:
                        return i, list(self.close)
                    return None
                if self.pivoted:
                    hit2 = self._step_post_pivot(tok)
                    if hit2 == "soft":
                        fix = self.close_after_nl if tok in self.nl_ids else self.close
                        return i + 1, list(fix)
                    if hit2 == "hard":
                        return i, list(self.close)
                    continue
                fired = self._step(tok, added32, added_rum)
                if fired is not None:
                    if self._can_pivot(len(self.tokens)):
                        fix = self.pivot_after_nl if tok in self.nl_ids else self.pivot
                        return i + 1, list(fix)
                    fix = self.close_after_nl if tok in self.nl_ids else self.close
                    return i + 1, list(fix)
            return None
        finally:
            del self.tokens[size:]
            del self.prev32[size:]
            for key, before in reversed(added32):
                if before is None:
                    self.last32.pop(key, None)
                else:
                    self.last32[key] = before
            for key_r in reversed(added_rum):
                lst = self.rum_occ.get(key_r)
                if lst:
                    lst.pop()
                    if not lst:
                        del self.rum_occ[key_r]
            self.runs = saved_runs
            self.trail = saved_trail
            self.rum_armed_at, self.rum_period = saved_armed

    def observe(self, token: int) -> None:
        tok = int(token)
        if not self.watching:
            return
        if tok in self.ends:
            self.done = True
            return
        if tok == self.think_end:
            self.open = False
            if self.pivoted:
                self.pivot_closed = True
            return
        if self.pivoted:
            hit2 = self._step_post_pivot(tok)
            if hit2 is not None:
                # Next committed tokens from close_after_nl / close will contain think_end and set open=False
                pass
            return
        fired = self._step(tok, None, None)
        if fired is not None:
            self.period = fired
            self.at = len(self.tokens)
            if self._can_pivot(len(self.tokens)):
                self.pivoted = True
                self.pivot_at = len(self.tokens)
                self.runs = [0] * (self.SHORT_MAX_P + 1)

    def _step_post_pivot(self, token: int) -> str | None:
        tokens = self.tokens
        tokens.append(token)
        self.prev32.append(0)
        n = len(tokens)
        post = n - self.pivot_at
        runs = self.runs
        for p in range(1, self.SHORT_MAX_P + 1):
            runs[p] = runs[p] + 1 if n - 1 - p >= self.pivot_at and tokens[n - 1 - p] == token else 0
            need_p = (
                self.NON_ALPHA_MIN_RUN
                if (self.non_alpha_ids and all(t in self.non_alpha_ids for t in tokens[n - p:n]))
                else 96
            )
            if runs[p] >= need_p and post >= 112:
                return "soft"
        soft_win = max(64, self.pivot_window - 128)
        if post >= soft_win and token in self.boundary_ids:
            return "soft"
        if post >= self.pivot_window:
            return "hard"
        return None

    def landed(self, kept: int, stopped: bool) -> int | None:
        if self.period is None or kept < self.at or (kept == self.at and stopped):
            return None
        return self.period

    def _step(
        self,
        token: int,
        added32: list[tuple[int, int | None]] | None,
        added_rum: list[int] | None,
    ) -> int | None:
        tokens = self.tokens
        tokens.append(token)
        n = len(tokens)

        # 1. Short verbatim cycle (exempting non-alphabetic LUT/table/box runs below NON_ALPHA_MIN_RUN)
        runs = self.runs
        fired = None
        na = self.non_alpha_ids
        for p in range(1, self.SHORT_MAX_P + 1):
            runs[p] = runs[p] + 1 if n - 1 - p >= 0 and tokens[n - 1 - p] == token else 0
            if fired is None and runs[p] >= self.SHORT_MIN_RUN:
                min_run = (
                    self.NON_ALPHA_MIN_RUN
                    if (na and all(t in na for t in tokens[n - p:n]))
                    else self.SHORT_MIN_RUN
                )
                if runs[p] >= min_run and n - min_run - p >= self.WARM_TOKENS:
                    fired = p
        if fired is not None:
            self.prev32.append(0)
            return fired

        # 2. Long verbatim repeat
        fired = self._check_long(n)
        self.prev32.append(0)
        if n >= self.LONG_GRAM:
            key32 = hash(tuple(tokens[n - self.LONG_GRAM:n]))
            before = self.last32.get(key32)
            self.prev32[n - 1] = before or 0
            self.last32[key32] = n
            if added32 is not None:
                added32.append((key32, before))
        if fired is not None:
            return fired

        # 3. Recurring non-prompt n-gram rumination loop
        if n >= self.rum_warm:
            gram = tuple(tokens[n - self.rum_gram:n])
            if len(set(gram)) >= self.rum_distinct:
                kr = hash(gram)
                if kr not in self.prompt_grams:
                    occ = self.rum_occ.get(kr)
                    if occ is None:
                        self.rum_occ[kr] = [n]
                        if added_rum is not None:
                            added_rum.append(kr)
                    elif n - occ[-1] >= self.RUM_MIN_GAP:
                        occ.append(n)
                        if added_rum is not None:
                            added_rum.append(kr)
                        cutoff = n - self.RUM_WINDOW
                        recent = [pos for pos in occ if pos >= cutoff]
                        if len(recent) >= self.rum_hits and self.rum_armed_at == 0:
                            self.rum_armed_at = n
                            self.rum_period = recent[-1] - recent[-2]
            if self.rum_armed_at > 0:
                if token in self.boundary_ids or (n - self.rum_armed_at) >= self.RUM_ALIGN_MAX:
                    return max(1, self.rum_period)
        return None

    def _check_long(self, n: int) -> int | None:
        if n < self.LONG_GRAM + self.LONG_MIN_P:
            return None
        tokens = self.tokens
        q = self.last32.get(hash(tuple(tokens[n - self.LONG_GRAM:n])), 0)
        while q > 0 and q + self.LONG_MIN_P > n:
            q = self.prev32[q - 1]
        if q == 0:
            return None
        p = n - q
        need = max(p, self.LONG_MIN_REP)
        if n < need + p:
            return None
        kept_p, kept_n, kept = self.trail
        if kept_p == p and kept_n == n - 1:
            count = kept + 1 if tokens[n - 1] == tokens[n - 1 - p] else 0
        else:
            count, i = 0, n - 1
            while count < need and tokens[i] == tokens[i - p]:
                count, i = count + 1, i - 1
        self.trail = (p, n, count)
        if count >= need:
            if self.non_alpha_ids and all(t in self.non_alpha_ids for t in tokens[n - p:n]) and count < self.NON_ALPHA_MIN_RUN:
                return None
            return p
        return None


class AnswerLoopGuard:
    """Verbatim-only post-``</think>`` degenerate loop guard.
    - Strictly terminal (``terminal = True``): ends runaway verbatim answer cycles cleanly with ``[eos_id]`` without
      triggering continuation re-prefill.
    - Uses ONLY exact verbatim repetition (never fuzzy n-gram rumination), exempts non-alphabetic LUT/table/box runs
      up to ``NON_ALPHA_MIN_RUN = 2048``, and suspends automatically once ``<｜DSML｜`` tool-call markup begins."""

    replay = False
    terminal = True
    gate_kind = "answer_loop"

    SHORT_MAX_P = 16
    SHORT_MIN_RUN = 192
    NON_ALPHA_MIN_RUN = 2048
    WARM_TOKENS = 64
    LONG_GRAM = 32
    LONG_MIN_P = 9
    LONG_MIN_REP = 512

    def __init__(
        self,
        think_end: int,
        eos_id: int,
        ends: Sequence[int] = (),
        boundary_ids: frozenset[int] = frozenset(),
        *,
        non_alpha_ids: frozenset[int] = frozenset(),
        dsml_id: int = DSV41_DSML_ID,
        prompt_ids: Sequence[int] = (),
        already_in_answer: bool = False,
    ) -> None:
        self.think_end = int(think_end)
        self.eos_id = int(eos_id)
        self.ends = frozenset(int(t) for t in ends)
        self.boundary_ids = boundary_ids
        self.non_alpha_ids = non_alpha_ids
        self.dsml_id = int(dsml_id)

        self.in_answer = bool(already_in_answer)
        self.in_dsml = False
        self.done = False
        self.fired = False
        self.period: int | None = None
        self.tokens: list[int] = []
        self.runs = [0] * (self.SHORT_MAX_P + 1)
        self.last32: dict[int, int] = {}
        self.prev32: list[int] = []
        self.trail = (0, 0, 0)

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        if self.done or self.fired or self.in_dsml:
            return None
        size = len(self.tokens)
        saved_in_ans = self.in_answer
        saved_dsml = self.in_dsml
        saved_runs = list(self.runs)
        saved_trail = self.trail
        added32: list[tuple[int, int | None]] = []
        try:
            for i, raw in enumerate(tokens):
                tok = int(raw)
                if tok in self.ends:
                    return None
                if not self.in_answer:
                    if tok == self.think_end:
                        self.in_answer = True
                    continue
                if tok == self.dsml_id:
                    self.in_dsml = True
                    return None
                hit = self._step(tok, added32)
                if hit is not None:
                    return i + 1, [self.eos_id]
            return None
        finally:
            self.in_answer = saved_in_ans
            self.in_dsml = saved_dsml
            del self.tokens[size:]
            del self.prev32[size:]
            for key, before in reversed(added32):
                if before is None:
                    self.last32.pop(key, None)
                else:
                    self.last32[key] = before
            self.runs = saved_runs
            self.trail = saved_trail

    def observe(self, token: int) -> None:
        tok = int(token)
        if self.done:
            return
        if tok in self.ends:
            self.done = True
            if self.period is not None:
                self.fired = True
            return
        if not self.in_answer:
            if tok == self.think_end:
                self.in_answer = True
            return
        if tok == self.dsml_id:
            self.in_dsml = True
            self.done = True
            return
        if self.in_dsml:
            return
        hit = self._step(tok, None)
        if hit is not None:
            self.period = hit
            self.fired = True
            self.done = True

    def _step(
        self,
        token: int,
        added32: list[tuple[int, int | None]] | None,
    ) -> int | None:
        tokens = self.tokens
        tokens.append(token)
        n = len(tokens)

        runs = self.runs
        fired = None
        na = self.non_alpha_ids
        for p in range(1, self.SHORT_MAX_P + 1):
            runs[p] = runs[p] + 1 if n - 1 - p >= 0 and tokens[n - 1 - p] == token else 0
            if fired is None and runs[p] >= self.SHORT_MIN_RUN:
                min_run = (
                    self.NON_ALPHA_MIN_RUN
                    if (na and all(t in na for t in tokens[n - p:n]))
                    else self.SHORT_MIN_RUN
                )
                if runs[p] >= min_run and n - min_run - p >= self.WARM_TOKENS:
                    fired = p
        if fired is not None:
            self.prev32.append(0)
            return fired

        fired = self._check_long(n)
        self.prev32.append(0)
        if n >= self.LONG_GRAM:
            key32 = hash(tuple(tokens[n - self.LONG_GRAM:n]))
            before = self.last32.get(key32)
            self.prev32[n - 1] = before or 0
            self.last32[key32] = n
            if added32 is not None:
                added32.append((key32, before))
        return fired

    def _check_long(self, n: int) -> int | None:
        if n < self.LONG_GRAM + self.LONG_MIN_P:
            return None
        tokens = self.tokens
        q = self.last32.get(hash(tuple(tokens[n - self.LONG_GRAM:n])), 0)
        while q > 0 and q + self.LONG_MIN_P > n:
            q = self.prev32[q - 1]
        if q == 0:
            return None
        p = n - q
        need = max(p, self.LONG_MIN_REP)
        if n < need + p:
            return None
        kept_p, kept_n, kept = self.trail
        if kept_p == p and kept_n == n - 1:
            count = kept + 1 if tokens[n - 1] == tokens[n - 1 - p] else 0
        else:
            count, i = 0, n - 1
            while count < need and tokens[i] == tokens[i - p]:
                count, i = count + 1, i - 1
        self.trail = (p, n, count)
        if count >= need:
            if self.non_alpha_ids and all(t in self.non_alpha_ids for t in tokens[n - p:n]) and count < self.NON_ALPHA_MIN_RUN:
                return None
            return p
        return None


# -- 2. Phase-Split Decoding (<think> -> Answer) & Full-Vocab Top-n*sigma Filtering ------------------------------------


def think_ids_for_cfg(cfg: Any) -> tuple[int, int, int] | None:
    """Return (asst_id, think_open_id, think_close_id) when the checkpoint uses DeepSeek-V4.1's vocabulary, else None."""
    vocab = int(getattr(cfg, "vocab_size", 0))
    if vocab <= DSV41_THINK_CLOSE_ID:
        return None
    return DSV41_ASST_ID, DSV41_THINK_OPEN_ID, DSV41_THINK_CLOSE_ID


def think_state_from_prompt(
    prompt: Sequence[int],
    cfg: Any = None,
    *,
    ids: tuple[int, int, int] | None = None,
) -> tuple[bool, bool]:
    """Determine (had_think, think_open) for the current assistant turn from ``prompt``:
    - Thinking turn open (<｜Assistant｜><think>...): (True, True)
    - Continuation after gate closed </think> (<｜Assistant｜><think>...</think>...): (True, False)
    - Non-thinking chat turn (<｜Assistant｜></think>): (False, False)."""
    if ids is None:
        ids = think_ids_for_cfg(cfg) if cfg is not None else (DSV41_ASST_ID, DSV41_THINK_OPEN_ID, DSV41_THINK_CLOSE_ID)
    if ids is None or not prompt:
        return False, False
    asst_id, open_id, close_id = ids
    asst_idx = -1
    for idx in range(len(prompt) - 1, -1, -1):
        if int(prompt[idx]) == asst_id:
            asst_idx = idx
            break
    if asst_idx >= 0:
        if asst_idx + 1 >= len(prompt) or int(prompt[asst_idx + 1]) != open_id:
            return False, False
        closed = any(int(t) == close_id for t in prompt[asst_idx + 2:])
        return True, not closed
    first_open = next((i for i, t in enumerate(prompt) if int(t) == open_id), -1)
    if first_open < 0:
        return False, False
    closed = any(int(t) == close_id for t in prompt[first_open + 1:])
    return True, not closed


def row_sampling(
    base: Sampling | None,
    had_think: bool,
    think_open: bool,
    answer_temp: float | None,
) -> Sampling | None:
    """Effective Sampling for a row given its phase: unchanged inside <think>, when had_think is False, or when
    the caller explicitly asked for a temperature already <= ``answer_temp``; switches to ``answer_temp`` (None = greedy
    when answer_temp == 0.0) once </think> has closed."""
    if answer_temp is None or not had_think or think_open or base is None:
        return base
    if answer_temp <= 0.0:
        return None
    if base.temperature <= answer_temp:
        return base
    return replace(base, temperature=float(answer_temp))


def row_nsigma(
    had_think: bool,
    think_open: bool,
    nsigma_think: float,
    nsigma_ans: float,
    eff_smp: Sampling | None,
) -> float:
    """Effective Top-n*sigma threshold for a row.
    Strictly 0.0 (0-ULP untouched) whenever ``had_think`` is False (e.g. ``thinking=False`` chat at any temperature)
    or when ``eff_smp`` is greedy."""
    if not had_think or eff_smp is None or eff_smp.temperature <= 0.0:
        return 0.0
    val = nsigma_think if think_open else nsigma_ans
    return float(val) if val > 0.0 else 0.0


def _all_gather_f64_matrix(w: Any, mat: torch.Tensor) -> torch.Tensor:
    """Gather float64 [M, C] across TP ranks -> [world, M, C] in rank order (uses 1-hop WC P2P fast_gather when active)."""
    M, C = mat.shape
    comm = getattr(w, "comm", None)
    world = int(getattr(w, "world", 1))
    if comm is None or world <= 1:
        return mat.unsqueeze(0)
    send = mat.contiguous().view(torch.float32).reshape(-1)
    recv = torch.empty((world * send.numel(),), dtype=torch.float32, device=mat.device)
    fast = getattr(comm, "all_gather_fast", None)
    if fast is not None:
        fast(send, recv)
    else:
        comm.all_gather(send, recv)
    return recv.view(world, M, 2 * C).view(torch.float64)


@triton.jit
def _nsigma_stats_kernel(
    LOGITS,
    ROWS,
    STATS,
    V_LOCAL: int,
    STRIDE_R: int,
    BLOCK: tl.constexpr,
):
    """Per-row [cnt, sum(z), sum(z^2), max(z)] in float64 across V_LOCAL vocabulary columns."""
    m = tl.program_id(0).to(tl.int64)
    row = tl.load(ROWS + m).to(tl.int64)
    base = LOGITS + row * STRIDE_R
    acc_cnt = tl.zeros((), dtype=tl.float64)
    acc_s1 = tl.zeros((), dtype=tl.float64)
    acc_s2 = tl.zeros((), dtype=tl.float64)
    acc_mx = tl.full((), float("-inf"), dtype=tl.float64)
    for col0 in range(0, V_LOCAL, BLOCK):
        cols = col0 + tl.arange(0, BLOCK)
        in_b = cols < V_LOCAL
        z = tl.load(base + cols, mask=in_b, other=float("-inf")).to(tl.float64)
        # Finite check: in_b and not +/-inf and not NaN (abs(z) < inf)
        finite = in_b & (z == z) & (z > float("-inf")) & (z < float("inf"))
        zf = tl.where(finite, z, 0.0)
        z_mx = tl.where(finite, z, float("-inf"))
        acc_cnt += tl.sum(tl.where(finite, 1.0, 0.0), axis=0)
        acc_s1 += tl.sum(zf, axis=0)
        acc_s2 += tl.sum(zf * zf, axis=0)
        blk_mx = tl.max(z_mx, axis=0)
        acc_mx = tl.maximum(acc_mx, blk_mx)
    tl.store(STATS + m * 4 + 0, acc_cnt)
    tl.store(STATS + m * 4 + 1, acc_s1)
    tl.store(STATS + m * 4 + 2, acc_s2)
    tl.store(STATS + m * 4 + 3, acc_mx)


@triton.jit
def _nsigma_mask_kernel(
    LOGITS,
    ROWS,
    GATHERED,
    V_LOCAL: int,
    STRIDE_R: int,
    M_ROWS: int,
    NSIGMA: float,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Mask row logits below global max(z) - n_sigma * std(z) to -inf in place on cloned buffer."""
    m = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    row = tl.load(ROWS + m).to(tl.int64)
    g_cnt = tl.zeros((), dtype=tl.float64)
    g_s1 = tl.zeros((), dtype=tl.float64)
    g_s2 = tl.zeros((), dtype=tl.float64)
    g_mx = tl.full((), float("-inf"), dtype=tl.float64)
    for r in tl.static_range(WORLD):
        off = (r * M_ROWS + m) * 4
        g_cnt += tl.load(GATHERED + off + 0)
        g_s1 += tl.load(GATHERED + off + 1)
        g_s2 += tl.load(GATHERED + off + 2)
        g_mx = tl.maximum(g_mx, tl.load(GATHERED + off + 3))
    denom = tl.maximum(g_cnt, 1.0)
    mean = g_s1 / denom
    var = tl.maximum(g_s2 / denom - mean * mean, 0.0)
    thresh = (g_mx - NSIGMA * tl.sqrt(var)).to(LOGITS.dtype.element_ty)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    in_b = cols < V_LOCAL
    ptr = LOGITS + row * STRIDE_R + cols
    val = tl.load(ptr, mask=in_b, other=float("-inf"))
    kept = tl.where(val >= thresh, val, float("-inf"))
    tl.store(ptr, kept, mask=in_b)


def apply_top_nsigma_torch(
    w: Any,
    logits: torch.Tensor,
    row_indices: Sequence[int],
    n_sigma: float,
) -> torch.Tensor:
    """Reference PyTorch implementation of full-vocab ``max(z) - n_sigma * std(z)`` tail masking."""
    if n_sigma <= 0.0 or not row_indices:
        return logits
    out = logits.clone()
    idx_t = torch.tensor([int(r) for r in row_indices], dtype=torch.int64, device=logits.device)
    sub = out.index_select(0, idx_t).double()               # [M, V_local]
    ok = torch.isfinite(sub)
    zf = torch.where(ok, sub, 0.0)
    cnt = ok.sum(dim=-1, dtype=torch.float64)
    s1 = zf.sum(dim=-1)
    s2 = (zf * zf).sum(dim=-1)
    mx = torch.where(ok, sub, float("-inf")).max(dim=-1).values
    gathered = _all_gather_f64_matrix(w, torch.stack([cnt, s1, s2, mx], dim=-1))    # [world, M, 4]
    W = gathered.shape[0]
    g_cnt = gathered[0, :, 0].clone()
    g_s1 = gathered[0, :, 1].clone()
    g_s2 = gathered[0, :, 2].clone()
    g_mx = gathered[0, :, 3].clone()
    for r in range(1, W):
        g_cnt = g_cnt + gathered[r, :, 0]
        g_s1 = g_s1 + gathered[r, :, 1]
        g_s2 = g_s2 + gathered[r, :, 2]
        g_mx = torch.maximum(g_mx, gathered[r, :, 3])
    denom = g_cnt.clamp(min=1.0)
    mean = g_s1 / denom
    var = (g_s2 / denom - mean * mean).clamp(min=0.0)
    thresh = (g_mx - float(n_sigma) * torch.sqrt(var)).to(out.dtype)
    rows_orig = out.index_select(0, idx_t)
    masked = torch.where(rows_orig >= thresh[:, None], rows_orig, torch.full_like(rows_orig, float("-inf")))
    out.index_copy_(0, idx_t, masked)
    return out


def apply_top_nsigma(
    w: Any,
    logits: torch.Tensor,
    row_indices: Sequence[int],
    n_sigma: float,
) -> torch.Tensor:
    """Return a copy of ``logits`` where ``row_indices`` have tokens below ``max(z) - n_sigma * std(z)`` masked to -inf.
    Uses 2 fused Triton kernels + 1-hop WC P2P ``all_gather_fast`` on CUDA, falling back to PyTorch on CPU."""
    if n_sigma <= 0.0 or not row_indices:
        return logits
    if not logits.is_cuda or logits.ndim != 2 or logits.stride(1) != 1:
        return apply_top_nsigma_torch(w, logits, row_indices, n_sigma)
    M = len(row_indices)
    V_local = int(logits.shape[1])
    out = logits.clone()
    rows_t = torch.tensor([int(r) for r in row_indices], dtype=torch.int32, device=logits.device)
    stats = torch.empty((M, 4), dtype=torch.float64, device=logits.device)
    _nsigma_stats_kernel[(M,)](out, rows_t, stats, V_local, int(out.stride(0)), BLOCK=1024, num_warps=8)
    gathered = _all_gather_f64_matrix(w, stats)             # [world, M, 4]
    W = int(gathered.shape[0])
    n_blk = (V_local + 1023) // 1024
    _nsigma_mask_kernel[(M, n_blk)](
        out, rows_t, gathered, V_local, int(out.stride(0)), M, float(n_sigma),
        WORLD=W, BLOCK=1024, num_warps=4,
    )
    return out


def apply_top_nsigma_grouped(
    w: Any,
    logits: torch.Tensor,
    row_nsigmas: Sequence[tuple[int, float]],
) -> torch.Tensor:
    """Apply ``apply_top_nsigma`` across ``(row_idx, n_sigma)`` pairs, grouping identical ``n_sigma`` values in
    deterministic ascending order so homogeneous batches run in a single collective and heterogeneous per-request
    overrides stay in rank lockstep."""
    groups: dict[float, list[int]] = {}
    for r, ns in row_nsigmas:
        if ns > 0.0:
            key = round(float(ns), 4)
            groups.setdefault(key, []).append(int(r))
    if not groups:
        return logits
    out = logits
    for ns_val in sorted(groups.keys()):
        out = apply_top_nsigma(w, out, groups[ns_val], ns_val)
    return out


# -- 3. Selective High-Entropy Soft Thinking (Continuous Concept Mixtures, CUDA-Graph Safe) ----------------------------


@triton.jit
def _embed_soft_b16(
    IDS,
    SOFT_IDS,
    SOFT_WTS,
    W,
    OUT,
    D: tl.constexpr,
    COPIES: tl.constexpr,
    K: tl.constexpr,
):
    """Row r, 64-dim group g:
    - Fast discrete path (SOFT_WTS[r, 0] == 1.0): loads W[IDS[r]], 0-ULP bit-identical to glue._embed_b16.
    - Soft concept mixture path (SOFT_WTS[r, 0] < 1.0): fp32 weighted sum sum_{j=0}^{K-1} w_j * W[SOFT_IDS[r, j]] -> bf16."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    d = g * 64 + tl.arange(0, 64)
    w0 = tl.load(SOFT_WTS + row * K + 0)
    if w0 == 1.0:
        tok = tl.load(IDS + row).to(tl.int64)
        v = tl.load(W + tok * D + d)
    else:
        acc = tl.zeros((64,), dtype=tl.float32)
        for j in tl.static_range(K):
            wj = tl.load(SOFT_WTS + row * K + j)
            tj = tl.load(SOFT_IDS + row * K + j).to(tl.int64)
            ej = tl.load(W + tj * D + d, mask=(wj > 0.0), other=0.0).to(tl.float32)
            acc += wj * ej
        v = acc.to(tl.bfloat16)
    for c in tl.static_range(COPIES):
        tl.store(OUT + row * (COPIES * D) + c * D + d, v)


def embed_soft(
    ids: torch.Tensor,
    soft_ids: torch.Tensor,
    soft_wts: torch.Tensor,
    table: torch.Tensor,
    dims: int,
    copies: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Embed ``ids[:R]`` with per-row soft mixtures ``(soft_ids[:R, K], soft_wts[:R, K])`` into ``out[:R, copies, dims]``.
    Falls back to pure PyTorch on CPU tensors for unit testing."""
    rows, K = soft_ids.shape[0], soft_ids.shape[1]
    if not table.is_cuda:
        for r in range(rows):
            w0 = float(soft_wts[r, 0].item())
            if w0 == 1.0:
                v = table[int(ids[r].item())]
            else:
                acc = torch.zeros((dims,), dtype=torch.float32, device=table.device)
                for j in range(K):
                    wj = float(soft_wts[r, j].item())
                    if wj > 0.0:
                        acc = acc + wj * table[int(soft_ids[r, j].item())].float()
                v = acc.to(table.dtype)
            out[r] = v.unsqueeze(0).expand(copies, dims)
        return out
    _embed_soft_b16[(rows, dims // 64)](ids, soft_ids, soft_wts, table, out, D=dims, COPIES=copies, K=K, num_warps=1)
    return out


def compute_soft_mixtures(
    w: Any,
    logits: torch.Tensor,
    row_indices: Sequence[int],
    samplings: Sequence[Sampling | None],
    k: int,
    max_p: float,
) -> list[tuple[list[int], list[float]] | None]:
    """For each row in ``row_indices``, compute exact global top-1 probability p_1 and top-K renormalized concept
    mixture across TP shards. Returns ``(top_ids_len_k, weights_len_k)`` where ``p_1 < max_p`` (high-entropy fork),
    else ``None`` (confident discrete step)."""
    M = len(row_indices)
    if M == 0 or k < 2:
        return [None] * M
    dev = logits.device
    idx_t = torch.tensor([int(r) for r in row_indices], dtype=torch.int64, device=dev)
    temps = torch.tensor(
        [max(float(s.temperature), 1e-6) if (s is not None and s.temperature > 0) else 1.0 for s in samplings],
        dtype=torch.float64,
        device=dev,
    )
    sub = logits.index_select(0, idx_t).double() / temps[:, None]       # [M, V_local]
    V_loc = sub.shape[1]
    kk = min(int(k), V_loc)
    loc_max = sub.max(dim=-1).values                                    # [M]
    loc_sum = torch.exp(sub - loc_max[:, None]).sum(dim=-1)             # [M]
    vals, cols = torch.topk(sub, kk, dim=-1)
    ids = (cols + int(getattr(w, "vocab_offset", 0))).to(torch.float64)
    packed = torch.cat([loc_max[:, None], loc_sum[:, None], vals, ids], dim=-1)     # [M, 2 + 2*kk]
    gathered = _all_gather_f64_matrix(w, packed)                        # [world, M, 2 + 2*kk]
    W = gathered.shape[0]

    g_max = gathered[:, :, 0].max(dim=0).values                         # [M]
    g_sum = torch.zeros((M,), dtype=torch.float64, device=dev)
    for r in range(W):
        g_sum = g_sum + gathered[r, :, 1] * torch.exp(gathered[r, :, 0] - g_max)

    cand_v = gathered[:, :, 2:2 + kk].permute(1, 0, 2).reshape(M, W * kk)
    cand_i = gathered[:, :, 2 + kk:2 + 2 * kk].to(torch.int64).permute(1, 0, 2).reshape(M, W * kk)
    # Deterministic global order: token id asc, then value desc
    o1 = torch.argsort(cand_i, dim=1, stable=True)
    cand_v, cand_i = cand_v.gather(1, o1), cand_i.gather(1, o1)
    o2 = torch.argsort(-cand_v, dim=1, stable=True)
    cand_v, cand_i = cand_v.gather(1, o2)[:, :k], cand_i.gather(1, o2)[:, :k]

    probs = torch.exp(cand_v - g_max[:, None]) / g_sum.clamp(min=1e-30)[:, None]    # [M, k_eff]
    probs_np = probs.cpu().numpy()
    ids_np = cand_i.cpu().numpy()

    out: list[tuple[list[int], list[float]] | None] = [None] * M
    for m, smp in enumerate(samplings):
        if smp is None or smp.temperature <= 0:
            continue
        p_row = probs_np[m]
        i_row = ids_np[m]
        p1 = float(p_row[0])
        if not math.isfinite(p1) or p1 >= max_p:
            continue
        # Respect top_p and min_p within the top-K concept candidates (token 0 always kept)
        keep_mask = np.zeros(len(p_row), dtype=bool)
        keep_mask[0] = True
        cum = float(p_row[0])
        top_p = float(smp.top_p) if smp.top_p > 0 else 1.0
        min_p_floor = float(smp.min_p) * p1 if smp.min_p > 0 else 0.0
        for j in range(1, len(p_row)):
            pj = float(p_row[j])
            if pj <= 0.0 or pj < min_p_floor:
                break
            if cum >= top_p:
                break
            keep_mask[j] = True
            cum += pj
        kept_p = np.where(keep_mask, p_row, 0.0)
        active = int(np.sum(kept_p > 0.0))
        if active < 2:
            continue
        total_p = float(kept_p.sum())
        if total_p <= 0.0:
            continue
        wts = (kept_p / total_p).astype(np.float32)
        if float(wts[0]) >= 0.9995:
            continue
        # Pad to exact length k if V_total < k
        ids_list = [int(x) for x in i_row.tolist()]
        wts_list = [float(x) for x in wts.tolist()]
        while len(ids_list) < k:
            ids_list.append(0)
            wts_list.append(0.0)
        out[m] = (ids_list[:k], wts_list[:k])
    return out


# -- 5. Engine-Native DeepConf: Exact Chosen Logprobs, Group/Tail Tracker, Pruning & Weighted Consensus ----------------


def compute_chosen_logprobs(
    w: Any,
    logits: torch.Tensor,
    row_indices: Sequence[int],
    chosen_ids: Sequence[int],
) -> list[float]:
    """Compute exact natural log-probabilities ``log softmax(logits[r])[chosen_ids[m]]`` across TP shards in ONE
    [M, 3] float64 all-gather."""
    M = len(row_indices)
    if M == 0:
        return []
    dev = logits.device
    idx_t = torch.tensor([int(r) for r in row_indices], dtype=torch.int64, device=dev)
    sub = logits.index_select(0, idx_t).double()                        # [M, V_local]
    V_loc = sub.shape[1]
    offset = int(getattr(w, "vocab_offset", 0))

    ok = torch.isfinite(sub)
    loc_max = torch.where(ok, sub, float("-inf")).max(dim=-1).values
    safe_max = torch.where(torch.isfinite(loc_max), loc_max, torch.zeros_like(loc_max))
    loc_sum = torch.where(ok, torch.exp(sub - safe_max[:, None]), 0.0).sum(dim=-1)

    tok_t = torch.tensor([int(t) - offset for t in chosen_ids], dtype=torch.int64, device=dev)
    own = (tok_t >= 0) & (tok_t < V_loc)
    clamped = tok_t.clamp(0, max(0, V_loc - 1))
    picked = sub.gather(1, clamped[:, None])[:, 0]
    loc_chosen = torch.where(own, picked, torch.zeros_like(picked))

    gathered = _all_gather_f64_matrix(w, torch.stack([loc_max, loc_sum, loc_chosen], dim=-1))   # [world, M, 3]
    W = gathered.shape[0]
    g_max = gathered[:, :, 0].max(dim=0).values
    g_sum = torch.zeros((M,), dtype=torch.float64, device=dev)
    g_chosen = torch.zeros((M,), dtype=torch.float64, device=dev)
    for r in range(W):
        rmax = gathered[r, :, 0]
        valid = torch.isfinite(rmax) & torch.isfinite(g_max)
        g_sum = g_sum + torch.where(valid, gathered[r, :, 1] * torch.exp(rmax - g_max), 0.0)
        g_chosen = g_chosen + gathered[r, :, 2]
    lse = g_max + torch.log(g_sum.clamp(min=1e-300))
    logp = (g_chosen - lse).clamp(max=0.0)
    return [float(x) if math.isfinite(float(x)) else -20.0 for x in logp.cpu().tolist()]


class ConfTracker:
    """Per-stream DeepConf sliding-window log-probability confidence tracker (Fu et al., DeepConf)."""

    def __init__(self, group_size: int = 256, tail_size: int = 512) -> None:
        self.group_size = int(group_size)
        self.tail_size = int(tail_size)
        self.count = 0
        self.total_sum = 0.0
        self.group_q: deque[float] = deque()
        self.group_sum = 0.0
        self.lowest_group_logprob: float | None = None
        self.current_group_logprob: float = 0.0
        self.tail_q: deque[float] = deque()
        self.tail_sum = 0.0
        self.answer_count = 0
        self.answer_sum = 0.0

    def update(self, logprobs: Sequence[float], in_answer_flags: Sequence[bool] | None = None) -> None:
        gs, ts = self.group_size, self.tail_size
        for idx, raw_lp in enumerate(logprobs):
            lp = max(-20.0, min(0.0, float(raw_lp)))
            self.count += 1
            self.total_sum += lp

            self.group_q.append(lp)
            self.group_sum += lp
            if len(self.group_q) > gs:
                self.group_sum -= self.group_q.popleft()
            cur_g = self.group_sum / len(self.group_q)
            self.current_group_logprob = cur_g
            if len(self.group_q) >= min(64, gs):
                if self.lowest_group_logprob is None or cur_g < self.lowest_group_logprob:
                    self.lowest_group_logprob = cur_g

            self.tail_q.append(lp)
            self.tail_sum += lp
            if len(self.tail_q) > ts:
                self.tail_sum -= self.tail_q.popleft()

            if in_answer_flags is not None and idx < len(in_answer_flags) and in_answer_flags[idx]:
                self.answer_count += 1
                self.answer_sum += lp

    def summary(self) -> dict[str, float | int]:
        if self.count == 0:
            return {
                "tokens": 0,
                "mean_logprob": -10.0,
                "tail_logprob": -10.0,
                "lowest_group_logprob": -10.0,
                "current_group_logprob": -10.0,
                "answer_mean_logprob": -10.0,
                "deepconf_score": -10.0,
            }
        mean_lp = self.total_sum / self.count
        tail_lp = self.tail_sum / len(self.tail_q) if self.tail_q else mean_lp
        low_g = self.lowest_group_logprob if self.lowest_group_logprob is not None else mean_lp
        ans_lp = self.answer_sum / self.answer_count if self.answer_count > 0 else tail_lp
        score = 0.50 * tail_lp + 0.35 * low_g + 0.15 * ans_lp
        return {
            "tokens": self.count,
            "mean_logprob": round(mean_lp, 6),
            "tail_logprob": round(tail_lp, 6),
            "lowest_group_logprob": round(low_g, 6),
            "current_group_logprob": round(self.current_group_logprob, 6),
            "answer_mean_logprob": round(ans_lp, 6),
            "deepconf_score": round(score, 6),
        }


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GPQA_FINAL_RE = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Da-d])\)|([A-D])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)
_ANS_IS_RE = re.compile(
    r"(?i:(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:))\s*(?:\*\*)?\s*\(?([A-D])\)?(?:\*\*)?(?=$|[\s\.\,\)\:\;\!\?\*])"
)


def _last_boxed(text: str) -> str | None:
    """Extract content of the last \\boxed{...} with balanced brace matching."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    inner = text[start:pos - 1].strip()
    # Unwrap \text{...} if present
    m = re.fullmatch(r"\\text\{\s*(.*?)\s*\}", inner)
    if m:
        inner = m.group(1).strip()
    return re.sub(r"\s+", "", inner) if inner else None


def extract_answer_and_syntax(content: str) -> tuple[str | None, bool]:
    """Extract ``(canonical_consensus_key, syntax_ok)`` from a finished reply's visible ``content``.
    - Math \\boxed{...}: ``("boxed:<norm>", True)``
    - Multiple-choice Final Answer: ``("mc:<A-D>", True)``
    - Python fenced code: checks ``ast.parse`` -> ``("code:<sha_or_ast>", True)`` or ``(None, False)`` on SyntaxError
    - Plain short answer: normalized text if <= 64 chars, else None (unique track)."""
    txt = (content or "").strip()
    if not txt:
        return None, False

    code_blocks = _CODE_FENCE_RE.findall(txt)
    if code_blocks:
        code = code_blocks[-1].strip()
        if not code:
            return None, False
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return None, False
        # Normalize docstrings/comments/whitespace via AST dump without line numbers
        # Keep identifier names only for top-level defs/classes, anonymize local structure modestly by exact AST dump
        norm_ast = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return f"py:{hash(norm_ast)}", True

    m_gpqa = list(_GPQA_FINAL_RE.finditer(txt))
    if m_gpqa:
        letter = (m_gpqa[-1].group(1) or m_gpqa[-1].group(2)).upper()
        return f"mc:{letter}", True

    boxed = _last_boxed(txt)
    if boxed is not None:
        if boxed in ("A", "B", "C", "D"):
            return f"mc:{boxed}", True
        return f"boxed:{boxed}", True

    m_ans = list(_ANS_IS_RE.finditer(txt))
    if m_ans:
        return f"mc:{m_ans[-1].group(1).upper()}", True

    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if lines and len(lines[-1]) <= 48 and len(txt) <= 256:
        return f"short:{re.sub(r'\\s+', ' ', lines[-1])}", True

    return None, True


def select_deepconf_winner(candidates: Sequence[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """Select the winning track index from ``candidates`` (each having ``result`` and ``index``) using
    DeepConf confidence-weighted consensus voting + AST/cap-hit filtering."""
    if not candidates:
        raise ValueError("select_deepconf_winner requires at least one candidate")

    scored: list[dict[str, Any]] = []
    for item in candidates:
        idx = int(item["index"])
        res = item["result"]
        content = (res.get("content") or "").strip()
        finish = res.get("finish") or ""
        stats_d = res.get("stats") or {}
        dc = stats_d.get("deepconf") or {}
        ans_loop_cut = bool(stats_d.get("answer_loop_cut"))
        score = float(dc.get("deepconf_score", -5.0))
        key, syntax_ok = extract_answer_and_syntax(content)
        valid = bool(content) and syntax_ok and finish != "pruned" and not ans_loop_cut
        # Strongly prefer clean stop over length cap-hit or AnswerLoopGuard-cut degenerate replies
        if finish == "length":
            score -= 0.75
        if ans_loop_cut:
            score -= 1.50
        weight = math.exp(max(-6.0, min(0.0, score)))
        scored.append({
            "index": idx,
            "valid": valid,
            "syntax_ok": syntax_ok,
            "has_content": bool(content),
            "finish": finish,
            "key": key,
            "score": score,
            "weight": weight,
            "tokens": int(res.get("completion_tokens") or 0),
        })

    pool = [c for c in scored if c["valid"]]
    if not pool:
        pool = [c for c in scored if c["has_content"] and c["finish"] != "pruned"]
    if not pool:
        pool = scored

    # Confidence-weighted consensus over tracks sharing a non-None answer key; unique tracks form singleton groups
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in pool:
        gkey = c["key"] if c["key"] is not None else f"__unique_{c['index']}"
        groups.setdefault(gkey, []).append(c)

    best_gkey, best_group = max(
        groups.items(),
        key=lambda kv: (sum(m["weight"] for m in kv[1]), max(m["score"] for m in kv[1]), -min(m["index"] for m in kv[1])),
    )
    winner = max(best_group, key=lambda m: (m["score"], -m["index"]))
    meta = {
        "n": len(candidates),
        "winner": winner["index"],
        "winner_score": round(winner["score"], 5),
        "winner_key": winner["key"],
        "consensus_size": len(best_group) if not best_gkey.startswith("__unique_") else 1,
        "valid_tracks": sum(1 for c in scored if c["valid"]),
        "pruned_tracks": sum(1 for c in scored if c["finish"] == "pruned"),
        "total_tokens_all_tracks": sum(c["tokens"] for c in scored),
    }
    return winner["index"], meta


def should_prune_straggler(
    live_tokens: int,
    live_in_think: bool,
    live_low_group_lp: float | None,
    done_valid: Sequence[dict[str, Any]],
    total_n: int,
) -> bool:
    """Decide whether an unfinished sibling track still inside <think> should be early-pruned:
    1. Consensus reached (>= 2 valid finished tracks share identical non-None key) AND straggler > max(3072, 1.25 * median_done_toks), OR
    2. Majority (>= ceil(0.75 * N), at least 2) valid tracks finished AND straggler > max(6144, 1.50 * max_done_toks)
       or live_low_group_lp < min_done_low_group_lp - 0.35."""
    if not live_in_think or len(done_valid) < 2:
        return False
    done_toks = sorted(int(d["tokens"]) for d in done_valid)
    med_toks = done_toks[len(done_toks) // 2]
    max_toks = done_toks[-1]

    key_counts: dict[str, int] = {}
    for d in done_valid:
        k = d.get("key")
        if k is not None:
            key_counts[k] = key_counts.get(k, 0) + 1
    has_consensus = any(cnt >= 2 for cnt in key_counts.values())

    if has_consensus and live_tokens > max(3072, int(1.25 * med_toks)):
        return True
    if has_consensus and live_low_group_lp is not None and live_tokens >= 2048:
        worst_done = min(float(d.get("low_group_lp", -10.0)) for d in done_valid)
        if live_low_group_lp < worst_done - 0.35:
            return True

    majority = max(2, math.ceil(0.75 * int(total_n)))
    if len(done_valid) >= majority:
        if live_tokens > max(6144, int(1.50 * max_toks)):
            return True
        if live_low_group_lp is not None and live_tokens > max(4096, int(1.15 * med_toks)):
            worst_done = min(float(d.get("low_group_lp", -10.0)) for d in done_valid)
            if live_low_group_lp < worst_done - 0.35:
                return True
    return False
