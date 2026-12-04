"""Engine-agnostic core primitives for DeepSeek-V4.1-Flash training-free IQ boosting:

1. SoftLandGate: Boundary-aligned ``</think>`` soft-landing before ``max_tokens`` runs out, reserving
   ``reserve`` tokens (default 1,920) for the final committed answer. Zero bit change on natural stops.
2. OverthinkLoopGuard: Catches short cycles (p <= 12, run >= 192), medium/long verbatim repeats (>= 512 tokens),
   and non-verbatim 16-gram rumination loops (>= 6 spaced hits inside 2,560 tokens after 1,536 tokens).
3. PhaseSplitState + apply_top_nsigma_logits: Keeps exploratory sampling (e.g., T=1.0) inside ``<think>``,
   switches to sharp synthesis (e.g., T_answer=0.10) once ``</think>`` closes (leaving ``thinking=False`` chat
   untouched), and masks full-vocabulary Gaussian logit tail noise below ``max(z) - n_sigma * std(z)``.
4. ConfTracker + select_deepconf_winner: Optional parallel confidence-weighted consensus + Python AST check.
"""

from __future__ import annotations

import ast
from collections import deque
import functools
import math
import re
import statistics
from typing import Any, Callable, Sequence

import torch

# Canonical DeepSeek-V4.1-Flash special token IDs
DSV41_ASST_ID = 128804          # <｜Assistant｜>
DSV41_THINK_OPEN_ID = 128821    # <think>
DSV41_THINK_CLOSE_ID = 128822   # </think>

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_MC_FINAL_RE = re.compile(
    r"(?i:Final Answer:)\s*(?:\*\*)?\s*(?:\(([A-Ja-j])\)|([A-J])(?=$|[\s\.\,\)\:\;\!\?\*]))(?:\*\*)?"
)


@functools.lru_cache(maxsize=4)
def _cached_boundary_sets(vocab_size: int, tok_obj_id: int, decode_fn: Callable[[list[int]], str]) -> tuple[frozenset[int], frozenset[int]]:
    boundary: set[int] = set()
    nl_end: set[int] = set()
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
    return frozenset(boundary), frozenset(nl_end)


def boundary_sets_for_tokenizer(tokenizer: Any) -> tuple[frozenset[int], frozenset[int]]:
    """Extract (sentence_or_newline_boundary_ids, newline_ending_ids) for a HuggingFace or tokenizers instance."""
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

    return _cached_boundary_sets(vsize, id(tokenizer), _dec)


class SoftLandGate:
    """Gracefully closes an open ``<think>`` block at a clean line/sentence boundary before ``max_tokens`` runs out,
    reserving ``reserve`` tokens for the final committed answer. Zero intervention when ``</think>`` closes naturally."""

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
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.think_end = int(think_end)
        self.close = [int(t) for t in close] if close else [self.think_end]
        self.close_after_nl = [int(t) for t in close_after_nl] if close_after_nl else list(self.close)
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.ends = frozenset(int(t) for t in ends)
        self.count = 0
        self.open = True
        self.fired = False

        if int(reserve) <= 0 or self.max_tokens < int(min_max_tokens):
            self.eff_reserve = 0
            self.hard_cut = 0
            self.soft_start = 0
        else:
            self.eff_reserve = min(int(reserve), self.max_tokens // 3)
            self.hard_cut = max(64, self.max_tokens - self.eff_reserve)
            window = min(192, max(16, self.eff_reserve // 8))
            self.soft_start = max(1, self.hard_cut - window)

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        """Inspect newly generated ``tokens``; return ``(keep_prefix_len, forced_close_tokens)`` if soft-landing triggers."""
        if not self.open or self.fired or self.hard_cut <= 0:
            return None
        for i, raw in enumerate(tokens):
            tok = int(raw)
            if tok == self.think_end or tok in self.ends:
                return None
            pos = self.count + i + 1
            if pos >= self.soft_start and tok in self.boundary_ids:
                fix = self.close_after_nl if tok in self.nl_ids else self.close
                self.fired = True
                return i + 1, list(fix)
            if pos >= self.hard_cut:
                self.fired = True
                return i, list(self.close)
        return None

    def observe(self, token: int) -> None:
        tok = int(token)
        self.count += 1
        if tok in self.ends or tok == self.think_end:
            self.open = False


class OverthinkLoopGuard:
    """Detects pathological repetition and non-verbatim rumination inside ``<think>``:
    1. Short verbatim cycles (period 1..12, run >= 192 after 64 warm tokens),
    2. Medium/long verbatim passages (32-gram anchor, period >= 9, verbatim repeat >= max(p, 512)),
    3. Recurring non-trivial 16-gram rumination loops (>= 6 spaced occurrences inside last 2,560 tokens after 1,536
       tokens, aligned to the next sentence/line boundary within 32 tokens)."""

    SHORT_MAX_P = 12
    SHORT_MIN_RUN = 192
    WARM_TOKENS = 64
    LONG_GRAM = 32
    LONG_MIN_P = 9
    LONG_MIN_REP = 512
    RUM_GRAM = 16
    RUM_DISTINCT = 7
    RUM_WARM = 1536
    RUM_WINDOW = 2560
    RUM_MIN_GAP = 48
    RUM_HITS = 6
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
    ) -> None:
        self.close = [int(t) for t in close]
        self.close_after_nl = [int(t) for t in close_after_nl] if close_after_nl is not None else list(self.close)
        self.think_end = int(think_end)
        self.ends = frozenset(int(t) for t in ends)
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids

        self.tokens: list[int] = []
        self.runs = [0] * (self.SHORT_MAX_P + 1)
        self.last32: dict[int, int] = {}
        self.prev32: list[int] = []
        self.trail = (0, 0, 0)

        self.rum_occ: dict[int, list[int]] = {}
        self.rum_armed_at: int = 0
        self.rum_period: int = 0

        self.open = True
        self.fired: tuple[int, int] | None = None

    def cut(self, tokens: Sequence[int]) -> tuple[int, list[int]] | None:
        if not self.open or self.fired is not None or not tokens:
            return None
        snap_len = len(self.tokens)
        snap_runs = list(self.runs)
        snap_trail = self.trail
        snap_armed = (self.rum_armed_at, self.rum_period)
        added32: list[tuple[int, int | None]] = []
        added16: list[int] = []

        hit: tuple[int, int, int] | None = None
        for i, raw in enumerate(tokens):
            tok = int(raw)
            if tok == self.think_end or tok in self.ends:
                break
            p = self._step(tok, added32, added16)
            if p is not None:
                hit = (i, p, tok)
                break

        for k16 in reversed(added16):
            occ = self.rum_occ[k16]
            occ.pop()
            if not occ:
                del self.rum_occ[k16]
        for k32, before in reversed(added32):
            if before is None:
                del self.last32[k32]
            else:
                self.last32[k32] = before
        del self.tokens[snap_len:]
        del self.prev32[snap_len:]
        self.runs = snap_runs
        self.trail = snap_trail
        self.rum_armed_at, self.rum_period = snap_armed

        if hit is None:
            return None
        i, p, tok = hit
        self.fired = (snap_len + i + 1, p)
        fix = self.close_after_nl if tok in self.nl_ids else self.close
        return i + 1, list(fix)

    def observe(self, token: int) -> None:
        if not self.open:
            return
        tok = int(token)
        if tok == self.think_end or tok in self.ends:
            self.open = False
            self.tokens.clear()
            self.last32.clear()
            self.prev32.clear()
            self.rum_occ.clear()
            return
        self._step(tok, None, None)

    def _step(
        self,
        token: int,
        added32: list[tuple[int, int | None]] | None,
        added16: list[int] | None,
    ) -> int | None:
        tokens = self.tokens
        tokens.append(token)
        n = len(tokens)

        runs = self.runs
        fired = None
        for p in range(1, self.SHORT_MAX_P + 1):
            runs[p] = runs[p] + 1 if n - 1 - p >= 0 and tokens[n - 1 - p] == token else 0
            if fired is None and runs[p] >= self.SHORT_MIN_RUN and n - self.SHORT_MIN_RUN - p >= self.WARM_TOKENS:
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

        if n >= self.RUM_WARM:
            gram16 = tuple(tokens[n - self.RUM_GRAM:n])
            if len(set(gram16)) >= self.RUM_DISTINCT:
                k16 = hash(gram16)
                occ = self.rum_occ.get(k16)
                if occ is None:
                    self.rum_occ[k16] = [n]
                    if added16 is not None:
                        added16.append(k16)
                elif n - occ[-1] >= self.RUM_MIN_GAP:
                    occ.append(n)
                    if added16 is not None:
                        added16.append(k16)
                    cutoff = n - self.RUM_WINDOW
                    recent = [pos for pos in occ if pos >= cutoff]
                    if len(recent) >= self.RUM_HITS and self.rum_armed_at == 0:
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
        return p if count >= need else None


class PhaseSplitState:
    """Tracks whether the current assistant turn opened a ``<think>`` block and whether ``</think>`` has closed."""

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
        last_open = -1
        last_close = -1
        for idx in range(len(prompt_ids) - 1, -1, -1):
            t = int(prompt_ids[idx])
            if t == self.open_id and last_open < 0:
                last_open = idx
            elif t == self.close_id and last_close < 0:
                last_close = idx
            elif t == self.asst_id:
                break
        if last_open < 0:
            return False, False
        return True, last_open > last_close

    def observe(self, token_id: int) -> None:
        t = int(token_id)
        if t == self.close_id:
            self.think_open = False
        elif t == self.open_id:
            self.had_think = True
            self.think_open = True

    def effective_temperature(self, base_temperature: float, answer_temp: float | None = 0.10) -> float:
        if answer_temp is None or not self.had_think or self.think_open or base_temperature <= 0.0:
            return base_temperature
        return min(float(base_temperature), float(answer_temp))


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
        score = 0.45 * low_g + 0.35 * tail_lp + 0.20 * ans_lp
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
            ast.parse(code)
            return None, True
        except SyntaxError:
            return None, False
    boxes = _BOXED_RE.findall(text)
    if boxes:
        ans = re.sub(r"\s+", "", boxes[-1]).strip()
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
    cur_low_group: float,
    done_valid: list[dict[str, Any]],
    total_tracks: int,
) -> bool:
    if not in_think or cur_tokens < 3072 or len(done_valid) < max(2, (total_tracks + 1) // 2):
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
    best_low = max(d["low_group_lp"] for d in done_valid)
    if cur_tokens > max(6144, int(med_toks * 1.6)) and math.isfinite(cur_low_group) and (cur_low_group < best_low - 0.35):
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
        dc = (res.get("stats") or {}).get("deepconf") or {}
        raw_score = float(dc.get("deepconf_score", -50.0))
        key, syntax_ok = extract_consensus_key(content)
        valid = bool(content) and finish != "length" and finish != "pruned" and syntax_ok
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
