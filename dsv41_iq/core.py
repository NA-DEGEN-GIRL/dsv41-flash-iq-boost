"""Engine-agnostic core primitives for DeepSeek-V4.1-Flash training-free IQ boosting (v0.2):

1. SoftLandGate + adaptive_reserve_for: Two-stage summarizing soft-landing (Stage-1 wrap-up cue inside ``<think>``
   followed by Stage-2 boundary-aligned ``</think>`` fallback + premature-EOS intercept) + ``max_tokens``-proportional
   answer reserve (2,560 @ 16K, 4,096 @ 24K-32K, 6,144 @ >=48K). Zero bit change on natural stops.
2. OverthinkLoopGuard + AnswerLoopGuard: Prompt-decontaminated 20-gram rumination + verbatim loop detector with
   optional Two-Stage Loop Pivot inside ``<think>``, plus verbatim-only DSML-safe post-``</think>`` answer loop guard.
3. PhaseSplitState + apply_top_nsigma_logits: Phase-aware temperature & split ``Top-n*sigma`` tail noise masking
   (strictly ``0-ULP`` untouched whenever ``had_think`` is False, e.g. ``thinking=False`` chat at any temperature,
   and immune to literal ``<think>`` tokens inside answer code).
4. ConfTracker + select_deepconf_winner: Optional parallel confidence-weighted consensus + Python AST check.
"""

from __future__ import annotations

import ast
from collections import deque
import functools
import hashlib
import math
import re
from typing import Any, Callable, Sequence

import torch

# Canonical DeepSeek-V4.1-Flash special token IDs
DSV41_ASST_ID = 128804          # <｜Assistant｜>
DSV41_THINK_OPEN_ID = 128821    # <think>
DSV41_THINK_CLOSE_ID = 128822   # </think>
DSV41_DSML_ID = 128825          # ｜DSML｜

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

_INTERNAL_THINK_CUES = (
    SOFT_LAND_WARN_TEXT,
    SOFT_LAND_WARN_AFTER_NL_TEXT,
    LOOP_PIVOT_TEXT,
    LOOP_PIVOT_AFTER_NL_TEXT,
)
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

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_MC_FINAL_RE = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Ja-j])\)|([A-J])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)


def visible_reasoning_without_cues(reasoning: str, finished: bool = True) -> str:
    """Strip engine-injected Stage-1 / Loop-Pivot bracketed directives while preserving strict prefix monotonicity
    across streaming SSE chunks (line-anchored on ``\\n[`` or start-of-string)."""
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


def strip_internal_think_cues(reasoning: str) -> str:
    """Remove any engine-injected Stage-1 / Loop-Pivot directives from user-facing ``reasoning_content``."""
    return visible_reasoning_without_cues(reasoning, finished=True)


def _last_boxed(text: str) -> str | None:
    """Extract the last ``\\boxed{...}`` expression supporting nested LaTeX braces (e.g. ``\\boxed{\\frac{1}{2}}``)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            if depth > 1:
                out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


@functools.lru_cache(maxsize=4)
def _cached_token_sets(
    vocab_size: int, tok_obj_id: int, decode_fn: Callable[[list[int]], str]
) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    boundary: set[int] = set()
    nl_end: set[int] = set()
    non_alpha: set[int] = set()
    limit = min(int(vocab_size), 131072)
    for tid in range(limit):
        try:
            s = decode_fn([tid])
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


def _tok_decode_helper(tokenizer: Any) -> tuple[int, Callable[[list[int]], str]]:
    if hasattr(tokenizer, "vocab_size"):
        vsize = int(tokenizer.vocab_size)
    elif callable(getattr(tokenizer, "get_vocab_size", None)):
        vsize = int(tokenizer.get_vocab_size())
    else:
        vsize = 129280

    def _dec(ids: list[int]) -> str:
        try:
            return tokenizer.decode(ids, skip_special_tokens=False)
        except TypeError:
            return tokenizer.decode(ids)

    return vsize, _dec


def boundary_sets_for_tokenizer(tokenizer: Any) -> tuple[frozenset[int], frozenset[int]]:
    """Extract (sentence_or_newline_boundary_ids, newline_ending_ids) for a HuggingFace or tokenizers instance."""
    vsize, _dec = _tok_decode_helper(tokenizer)
    b_ids, nl_ids, _ = _cached_token_sets(vsize, id(tokenizer), _dec)
    return b_ids, nl_ids


def non_alpha_ids_for_tokenizer(tokenizer: Any) -> frozenset[int]:
    """Return token IDs containing zero alphabetic characters (digits, punctuation, whitespace, table/box chars)."""
    vsize, _dec = _tok_decode_helper(tokenizer)
    _, _, na_ids = _cached_token_sets(vsize, id(tokenizer), _dec)
    return na_ids


def adaptive_reserve_for(
    base_reserve: int,
    max_tokens: int,
    *,
    adaptive: bool = False,
    min_max_tokens: int = 2048,
) -> int:
    """Scale post-``</think>`` token reserve with ``max_tokens`` so long code/derivation answers do not truncate."""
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
    n = len(prompt_ids)
    if n < gram or gram <= 0:
        return frozenset()
    pts = [int(t) for t in prompt_ids]
    return frozenset(hash(tuple(pts[i:i + gram])) for i in range(n - gram + 1))


class SoftLandGate:
    """Gracefully lands an open ``<think>`` block before ``max_tokens`` runs out (single-stage or two-stage
    summarizing landing + premature-EOS intercept). Pure read-only ``cut()``; state mutates only in ``observe()``."""

    replay = False
    terminal = False
    gate_kind = "soft_land"

    def __init__(
        self,
        max_tokens: int,
        reserve: int = 1920,
        *,
        close: Sequence[int] = (),
        close_after_nl: Sequence[int] = (),
        think_end: int = DSV41_THINK_CLOSE_ID,
        boundary_ids: frozenset[int] = frozenset(),
        nl_ids: frozenset[int] = frozenset(),
        ends: Sequence[int] = (),
        min_max_tokens: int = 2048,
        two_stage: bool = False,
        adaptive: bool = False,
        warn: Sequence[int] | None = None,
        warn_after_nl: Sequence[int] | None = None,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.think_end = int(think_end)
        self.close = [int(t) for t in close] if close else [self.think_end]
        self.close_after_nl = [int(t) for t in close_after_nl] if close_after_nl else list(self.close)
        self.warn = [int(t) for t in warn] if warn else []
        self.warn_after_nl = [int(t) for t in warn_after_nl] if warn_after_nl else self.warn
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.ends = frozenset(int(t) for t in ends)

        self.count = 0
        self.open = True
        self.stage = 0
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

    def in_eos_intercept_zone(self, next_pos: int | None = None) -> bool:
        """True when open ``<think>`` is inside the Stage-1/Stage-2 landing zone where premature EOS must be blocked."""
        if not self.open or self.forced_close or self.hard_cut <= 0:
            return False
        p = (self.count + 1) if next_pos is None else int(next_pos)
        return bool(self.stage == 1 or (self.stage1_soft > 0 and p >= self.stage1_soft) or p >= self.soft_start)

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
                if self.in_eos_intercept_zone(pos):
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
    """Detects pathological repetition and prompt-decontaminated 20-gram rumination inside ``<think>``,
    with optional Two-Stage Loop Pivot (``loop_pivot=True``) and non-alphabetic LUT/table run protection."""

    replay = False
    terminal = False

    SHORT_MAX_P = 12
    SHORT_MIN_RUN = 192
    NON_ALPHA_MIN_RUN = 2048
    WARM_TOKENS = 64
    LONG_GRAM = 32
    LONG_MIN_P = 9
    LONG_MIN_REP = 512
    RUM_WINDOW = 2560
    RUM_MIN_GAP = 48
    RUM_ALIGN_MAX = 32

    def __init__(
        self,
        close: Sequence[int],
        think_end: int = DSV41_THINK_CLOSE_ID,
        ends: Sequence[int] = (),
        *,
        close_after_nl: Sequence[int] | None = None,
        boundary_ids: frozenset[int] = frozenset(),
        nl_ids: frozenset[int] = frozenset(),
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
        self.close_after_nl = [int(t) for t in close_after_nl] if close_after_nl is not None else list(self.close)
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

        self.tokens: list[int] = []
        self.runs = [0] * (self.SHORT_MAX_P + 1)
        self.last32: dict[int, int] = {}
        self.prev32: list[int] = []
        self.trail = (0, 0, 0)
        self.rum_occ: dict[int, list[int]] = {}
        self.rum_armed_at: int = 0
        self.rum_period: int = 0

        self.open = True
        self.done = False
        self.pivoted = False
        self.pivot_at = 0
        self.pivot_closed = False
        self.period: int | None = None
        self.at = 0
        self.fired: tuple[int, int] | None = None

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

    def landed(self, kept: int, stopped: bool) -> int | None:
        if self.period is None or kept < self.at or (kept == self.at and stopped):
            return None
        return self.period

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        if not self.watching or not tokens:
            return None
        snap_len = len(self.tokens)
        snap_runs = list(self.runs)
        snap_trail = self.trail
        snap_armed = (self.rum_armed_at, self.rum_period)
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
                p = self._step(tok, added32, added_rum)
                if p is not None:
                    if self._can_pivot(len(self.tokens)):
                        fix = self.pivot_after_nl if tok in self.nl_ids else self.pivot
                        return i + 1, list(fix)
                    fix = self.close_after_nl if tok in self.nl_ids else self.close
                    return i + 1, list(fix)
            return None
        finally:
            for kr in reversed(added_rum):
                occ = self.rum_occ.get(kr)
                if occ:
                    occ.pop()
                    if not occ:
                        del self.rum_occ[kr]
            for k32, before in reversed(added32):
                if before is None:
                    self.last32.pop(k32, None)
                else:
                    self.last32[k32] = before
            del self.tokens[snap_len:]
            del self.prev32[snap_len:]
            self.runs = snap_runs
            self.trail = snap_trail
            self.rum_armed_at, self.rum_period = snap_armed

    def observe(self, token: int) -> None:
        if not self.watching:
            return
        tok = int(token)
        if tok in self.ends:
            self.done = True
            return
        if tok == self.think_end:
            self.open = False
            if self.pivoted:
                self.pivot_closed = True
            return
        if self.pivoted:
            self._step_post_pivot(tok)
            return
        p = self._step(tok, None, None)
        if p is not None:
            self.period = p
            self.at = len(self.tokens)
            self.fired = (self.at, p)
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
        for p in range(1, self.SHORT_MAX_P + 1):
            self.runs[p] = self.runs[p] + 1 if n - 1 - p >= self.pivot_at and tokens[n - 1 - p] == token else 0
            need_p = (
                self.NON_ALPHA_MIN_RUN
                if (self.non_alpha_ids and all(t in self.non_alpha_ids for t in tokens[n - p:n]))
                else 96
            )
            if self.runs[p] >= need_p and post >= 112:
                return "soft"
        if post >= max(64, self.pivot_window - 128) and token in self.boundary_ids:
            return "soft"
        if post >= self.pivot_window:
            return "hard"
        return None

    def _step(
        self,
        token: int,
        added32: list[tuple[int, int | None]] | None,
        added_rum: list[int] | None,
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
        if fired is not None:
            return fired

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
      up to ``NON_ALPHA_MIN_RUN = 2048``, and suspends automatically once ``<｜DSML｜`` tool-call markup begins,
      preventing false positives on JSON arrays, SQL batches, unit tests, Markdown tables, LUTs, and tool calls."""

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
        think_end: int = DSV41_THINK_CLOSE_ID,
        eos_id: int = 1,
        ends: Sequence[int] = (1,),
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
        if self.done or self.fired or self.in_dsml or not tokens:
            return None
        size = len(self.tokens)
        saved_in = self.in_answer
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
            self.in_answer = saved_in
            self.in_dsml = saved_dsml
            del self.tokens[size:]
            del self.prev32[size:]
            for k32, before in reversed(added32):
                if before is None:
                    self.last32.pop(k32, None)
                else:
                    self.last32[k32] = before
            self.runs = saved_runs
            self.trail = saved_trail

    def observe(self, token: int) -> None:
        if self.done:
            return
        tok = int(token)
        if tok in self.ends:
            self.done = True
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
        fired = None
        na = self.non_alpha_ids
        for p in range(1, self.SHORT_MAX_P + 1):
            self.runs[p] = self.runs[p] + 1 if n - 1 - p >= 0 and tokens[n - 1 - p] == token else 0
            if fired is None and self.runs[p] >= self.SHORT_MIN_RUN:
                min_run = (
                    self.NON_ALPHA_MIN_RUN
                    if (na and all(t in na for t in tokens[n - p:n]))
                    else self.SHORT_MIN_RUN
                )
                if self.runs[p] >= min_run and n - min_run - p >= self.WARM_TOKENS:
                    fired = p
        if fired is not None:
            self.prev32.append(0)
            return fired

        if n >= self.LONG_GRAM + self.LONG_MIN_P:
            q = self.last32.get(hash(tuple(tokens[n - self.LONG_GRAM:n])), 0)
            while q > 0 and q + self.LONG_MIN_P > n:
                q = self.prev32[q - 1]
            if q > 0:
                p = n - q
                need = max(p, self.LONG_MIN_REP)
                if n >= need + p:
                    kept_p, kept_n, kept = self.trail
                    if kept_p == p and kept_n == n - 1:
                        cnt = kept + 1 if tokens[n - 1] == tokens[n - 1 - p] else 0
                    else:
                        cnt, ii = 0, n - 1
                        while cnt < need and tokens[ii] == tokens[ii - p]:
                            cnt, ii = cnt + 1, ii - 1
                    self.trail = (p, n, cnt)
                    if cnt >= need:
                        if not (na and all(t in na for t in tokens[n - p:n])) or cnt >= self.NON_ALPHA_MIN_RUN:
                            fired = p
        self.prev32.append(0)
        if n >= self.LONG_GRAM:
            key32 = hash(tuple(tokens[n - self.LONG_GRAM:n]))
            before = self.last32.get(key32)
            self.prev32[n - 1] = before or 0
            self.last32[key32] = n
            if added32 is not None:
                added32.append((key32, before))
        return fired


class PhaseSplitState:
    """Tracks whether the current assistant turn opened a ``<think>`` block and whether ``</think>`` has closed.
    Immune to literal ``<think>`` tokens emitted inside answer code or ``thinking=False`` turns."""

    def __init__(
        self,
        prompt_ids: Sequence[int],
        *,
        asst_id: int = DSV41_ASST_ID,
        think_open_id: int = DSV41_THINK_OPEN_ID,
        think_close_id: int = DSV41_THINK_CLOSE_ID,
    ) -> None:
        self.asst_id = int(asst_id)
        self.open_id = int(think_open_id)
        self.close_id = int(think_close_id)
        self.had_think, self.think_open = self._scan_prompt(prompt_ids)

    def _scan_prompt(self, prompt_ids: Sequence[int]) -> tuple[bool, bool]:
        if not prompt_ids:
            return False, False
        asst_idx = -1
        for idx in range(len(prompt_ids) - 1, -1, -1):
            if int(prompt_ids[idx]) == self.asst_id:
                asst_idx = idx
                break
        if asst_idx >= 0:
            if asst_idx + 1 >= len(prompt_ids) or int(prompt_ids[asst_idx + 1]) != self.open_id:
                return False, False
            closed = any(int(t) == self.close_id for t in prompt_ids[asst_idx + 2:])
            return True, not closed
        # Fallback when raw completion prompt omits <｜Assistant｜>
        first_open = next((i for i, t in enumerate(prompt_ids) if int(t) == self.open_id), -1)
        if first_open < 0:
            return False, False
        closed = any(int(t) == self.close_id for t in prompt_ids[first_open + 1:])
        return True, not closed

    def observe(self, token_id: int) -> None:
        if int(token_id) == self.close_id:
            self.think_open = False

    def effective_temperature(self, base_temperature: float, answer_temp: float | None = None) -> float:
        if answer_temp is None or not self.had_think or self.think_open or base_temperature <= 0.0:
            return base_temperature
        return min(float(base_temperature), float(answer_temp))

    def effective_nsigma(
        self,
        base_temperature: float,
        nsigma_think: float = 2.8,
        nsigma_ans: float = 0.0,
        answer_temp: float | None = None,
    ) -> float:
        """Strictly 0.0 whenever ``had_think`` is False (e.g., ``thinking=False`` chat at any temperature)."""
        eff_t = self.effective_temperature(base_temperature, answer_temp)
        if not self.had_think or eff_t <= 0.0:
            return 0.0
        val = nsigma_think if self.think_open else nsigma_ans
        return float(val) if val > 0.0 else 0.0


def apply_top_nsigma_logits(logits: torch.Tensor, n_sigma: float = 2.8) -> torch.Tensor:
    """Mask full-vocabulary Gaussian tail logits below ``max(z) - n_sigma * std(z)`` to ``-inf``."""
    if n_sigma <= 0.0:
        return logits
    orig_1d = logits.ndim == 1
    z = logits.unsqueeze(0) if orig_1d else logits
    zd = z.double()
    ok = torch.isfinite(zd)
    zf = torch.where(ok, zd, 0.0)
    cnt = ok.sum(dim=-1, keepdim=True, dtype=torch.float64).clamp(min=1.0)
    mean = zf.sum(dim=-1, keepdim=True) / cnt
    var = ((zf * zf).sum(dim=-1, keepdim=True) / cnt - mean * mean).clamp(min=0.0)
    mx = torch.where(ok, zd, float("-inf")).max(dim=-1, keepdim=True).values
    thresh = (mx - float(n_sigma) * torch.sqrt(var)).to(z.dtype)
    masked = torch.where(z >= thresh, z, torch.full_like(z, float("-inf")))
    return masked.squeeze(0) if orig_1d else masked


class ConfTracker:
    """Sliding-window chosen-token logprob tracker for DeepConf straggler pruning & consensus weighting."""

    def __init__(self, group_size: int = 256, tail_size: int = 512) -> None:
        self.group_size = int(group_size)
        self.tail_size = int(tail_size)
        self.win: deque[float] = deque()
        self.win_sum = 0.0
        self.lowest_group_lp = float("inf")
        self.tail: deque[float] = deque()
        self.tail_sum = 0.0
        self.total_lp = 0.0
        self.total_n = 0
        self.ans_lp = 0.0
        self.ans_n = 0

    def update(self, logprobs: Sequence[float], is_answer_flags: Sequence[bool]) -> None:
        for lp_raw, is_ans in zip(logprobs, is_answer_flags):
            lp = max(float(lp_raw), -25.0)
            self.total_lp += lp
            self.total_n += 1
            if is_ans:
                self.ans_lp += lp
                self.ans_n += 1
            self.win.append(lp)
            self.win_sum += lp
            if len(self.win) > self.group_size:
                self.win_sum -= self.win.popleft()
            if len(self.win) == self.group_size:
                g = self.win_sum / self.group_size
                if g < self.lowest_group_lp:
                    self.lowest_group_lp = g
            self.tail.append(lp)
            self.tail_sum += lp
            if len(self.tail) > self.tail_size:
                self.tail_sum -= self.tail.popleft()

    def summary(self) -> dict[str, float | int]:
        if self.total_n == 0:
            return {
                "tokens": 0,
                "mean_logprob": 0.0,
                "lowest_group_logprob": 0.0,
                "tail_logprob": 0.0,
                "answer_mean_logprob": 0.0,
                "deepconf_score": -99.0,
            }
        mean_lp = self.total_lp / self.total_n
        low_g = self.lowest_group_lp if math.isfinite(self.lowest_group_lp) else mean_lp
        tail_lp = self.tail_sum / len(self.tail) if self.tail else mean_lp
        ans_lp = self.ans_lp / self.ans_n if self.ans_n > 0 else tail_lp
        score = 0.50 * tail_lp + 0.35 * low_g + 0.15 * ans_lp
        return {
            "tokens": self.total_n,
            "mean_logprob": round(mean_lp, 5),
            "lowest_group_logprob": round(low_g, 5),
            "tail_logprob": round(tail_lp, 5),
            "answer_mean_logprob": round(ans_lp, 5),
            "deepconf_score": round(score, 5),
        }


def extract_consensus_key(content: str) -> tuple[str | None, bool]:
    text = (content or "").strip()
    if not text:
        return None, False
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        code = blocks[-1].strip()
        try:
            tree = ast.parse(code)
            norm = hashlib.sha1(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:12]
            return f"py:{norm}", True
        except SyntaxError:
            return None, False
    boxed = _last_boxed(text)
    if boxed:
        ans = re.sub(r"\s+", "", boxed).strip()
        if ans:
            return f"boxed:{ans}", True
    mc = _MC_FINAL_RE.findall(text)
    if mc:
        last = mc[-1]
        letter = (last[0] or last[1]).upper()
        if letter:
            return f"mc:{letter}", True
    return None, True


def should_prune_straggler(
    cur_tokens: int,
    in_think: bool,
    cur_low_group: float | None,
    done_valid: list[dict[str, Any]],
    total_tracks: int,
) -> bool:
    if not in_think or cur_tokens < 2048 or len(done_valid) < max(2, (total_tracks + 1) // 2):
        return False
    done_toks = sorted(d["tokens"] for d in done_valid)
    med_toks = done_toks[len(done_toks) // 2]
    key_counts: dict[str, int] = {}
    for d in done_valid:
        k = d.get("key")
        if k:
            key_counts[k] = key_counts.get(k, 0) + 1
    has_consensus = any(c >= 2 for c in key_counts.values())
    if has_consensus and cur_tokens > max(3072, int(med_toks * 1.25)):
        return True
    worst_done = min(float(d.get("low_group_lp", -1.0)) for d in done_valid)
    if (
        cur_low_group is not None
        and cur_tokens > max(6144, int(med_toks * 1.6))
        and math.isfinite(cur_low_group)
        and (cur_low_group < worst_done - 0.35)
    ):
        return True
    return False


def select_deepconf_winner(candidates: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    if not candidates:
        return 0, {}
    scored = []
    for item in candidates:
        idx = int(item["index"])
        res = item["result"]
        content = (res.get("content") or "").strip()
        finish = res.get("finish")
        stats_d = res.get("stats") or {}
        dc = stats_d.get("deepconf") or {}
        ans_loop_cut = bool(stats_d.get("answer_loop_cut"))
        raw_score = float(dc.get("deepconf_score", -5.0))
        key, syntax_ok = extract_consensus_key(content)
        valid = bool(content) and finish != "length" and finish != "pruned" and syntax_ok and not ans_loop_cut
        weight = math.exp(max(-12.0, min(0.0, raw_score))) if valid else 1e-7
        scored.append(
            {
                "index": idx,
                "valid": valid,
                "syntax_ok": syntax_ok,
                "key": key,
                "score": raw_score if valid else (raw_score - 20.0),
                "weight": weight,
                "tokens": int(res.get("completion_tokens") or 0),
                "pruned": finish == "pruned",
            }
        )
    key_groups: dict[str, float] = {}
    key_counts: dict[str, int] = {}
    for s in scored:
        if s["valid"] and s["key"] is not None:
            k = s["key"]
            key_groups[k] = key_groups.get(k, 0.0) + s["weight"]
            key_counts[k] = key_counts.get(k, 0) + 1

    if key_groups:
        best_key = max(key_groups.keys(), key=lambda k: (key_groups[k], key_counts[k]))
        pool = [s for s in scored if s["valid"] and s["key"] == best_key]
        winner = max(pool, key=lambda s: s["score"])
        consensus_size = key_counts[best_key]
    else:
        best_key = None
        valid_pool = [s for s in scored if s["valid"]]
        winner = max(valid_pool or scored, key=lambda s: s["score"])
        consensus_size = 1

    return winner["index"], {
        "n_tracks": len(scored),
        "winner": winner["index"],
        "consensus_key": best_key,
        "consensus_size": consensus_size,
        "pruned_tracks": sum(1 for s in scored if s["pruned"]),
        "total_tokens_all_tracks": sum(s["tokens"] for s in scored),
        "tracks": scored,
    }
