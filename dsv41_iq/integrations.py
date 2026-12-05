"""Drop-in LogitsProcessor adapters for vLLM (V0/V1), SGLang, and HuggingFace ``transformers.generate``.

When wired as a per-request LogitsProcessor, this single stateful processor implements the ``v0.2.0`` reliability
guards inside any PyTorch logit-sampling loop:
1. ``SoftLandGate`` (two-stage summarizing cue + adaptive post-``</think>`` reserve + pre-sampling premature-EOS masking),
2. ``OverthinkLoopGuard`` + ``AnswerLoopGuard`` (prompt-clean 20-gram + pivot inside ``<think>``, verbatim DSML-safe
   answer loop stop),
3. Optional ``PhaseSplitState`` + ``apply_top_nsigma_logits`` (strictly ``0-ULP`` untouched on ``thinking=False`` chat).
"""

from __future__ import annotations

from typing import Sequence
import torch

from .core import (
    DSV41_ASST_ID,
    DSV41_DSML_ID,
    DSV41_THINK_CLOSE_ID,
    DSV41_THINK_OPEN_ID,
    AnswerLoopGuard,
    OverthinkLoopGuard,
    PhaseSplitState,
    SoftLandGate,
    adaptive_reserve_for,
    apply_top_nsigma_logits,
)


class DSV41IQLogitsProcessor:
    """Stateful per-request LogitsProcessor compatible with both:
    - HuggingFace ``transformers``: ``__call__(input_ids: LongTensor [B, S], scores: FloatTensor [B, V]) -> FloatTensor``
    - vLLM per-request processor: ``__call__(prompt_tokens_ids: Sequence[int], past_tokens_ids: Sequence[int], logits: Tensor) -> Tensor``
    """

    def __init__(
        self,
        *,
        max_tokens: int = 32768,
        base_temperature: float = 1.0,
        answer_temp: float | None = None,
        top_nsigma: float | None = None,
        top_nsigma_think: float = 0.0,
        top_nsigma_ans: float = 0.0,
        soft_land_reserve: int = 1920,
        soft_land_two_stage: bool = True,
        soft_land_adaptive: bool = True,
        overthink_guard: bool = True,
        loop_pivot: bool = True,
        answer_loop_guard: bool = True,
        close_tokens: Sequence[int] = (DSV41_THINK_CLOSE_ID,),
        close_after_nl: Sequence[int] | None = None,
        warn_tokens: Sequence[int] = (),
        warn_after_nl: Sequence[int] | None = None,
        pivot_tokens: Sequence[int] = (),
        pivot_after_nl: Sequence[int] | None = None,
        boundary_ids: frozenset[int] = frozenset(),
        nl_ids: frozenset[int] = frozenset(),
        non_alpha_ids: frozenset[int] = frozenset(),
        eos_ids: Sequence[int] = (1,),
        asst_id: int = DSV41_ASST_ID,
        think_open_id: int = DSV41_THINK_OPEN_ID,
        think_close_id: int = DSV41_THINK_CLOSE_ID,
        dsml_id: int = DSV41_DSML_ID,
    ) -> None:
        self.base_temperature = float(base_temperature)
        self.answer_temp = answer_temp
        if top_nsigma is not None:
            self.nsigma_think = max(0.0, float(top_nsigma))
        else:
            self.nsigma_think = max(0.0, float(top_nsigma_think))
        self.nsigma_ans = max(0.0, float(top_nsigma_ans))

        self.soft_land_reserve = int(soft_land_reserve)
        self.soft_land_two_stage = bool(soft_land_two_stage)
        self.soft_land_adaptive = bool(soft_land_adaptive)
        self.overthink_guard = bool(overthink_guard)
        self.loop_pivot = bool(loop_pivot)
        self.answer_loop_guard = bool(answer_loop_guard)
        self.close_tokens = tuple(int(x) for x in close_tokens)
        self.close_after_nl = tuple(int(x) for x in (close_after_nl or close_tokens))
        self.warn_tokens = tuple(int(x) for x in warn_tokens)
        self.warn_after_nl = tuple(int(x) for x in (warn_after_nl or warn_tokens))
        self.pivot_tokens = tuple(int(x) for x in pivot_tokens)
        self.pivot_after_nl = tuple(int(x) for x in (pivot_after_nl or pivot_tokens))
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.non_alpha_ids = non_alpha_ids
        self.eos_ids = tuple(int(x) for x in eos_ids)
        self.asst_id = int(asst_id)
        self.think_open_id = int(think_open_id)
        self.think_close_id = int(think_close_id)
        self.dsml_id = int(dsml_id)
        self.max_tokens = int(max_tokens)

        self._initialized = False
        self._seen_past = 0
        self._forced_queue: list[int] = []
        self._forcing_steps_left = 0
        self._phase: PhaseSplitState | None = None
        self._soft_gate: SoftLandGate | None = None
        self._loop_guard: OverthinkLoopGuard | None = None
        self._ans_guard: AnswerLoopGuard | None = None

    def _enqueue_forced(self, seq: Sequence[int]) -> None:
        items = [int(x) for x in seq]
        self._forced_queue.extend(items)
        self._forcing_steps_left += len(items)

    def _ensure_init(self, prompt_ids: Sequence[int]) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._phase = PhaseSplitState(
            prompt_ids,
            asst_id=self.asst_id,
            think_open_id=self.think_open_id,
            think_close_id=self.think_close_id,
        )
        if self._phase.think_open:
            eff_res = adaptive_reserve_for(
                self.soft_land_reserve, self.max_tokens, adaptive=self.soft_land_adaptive
            )
            if self.soft_land_reserve > 0:
                self._soft_gate = SoftLandGate(
                    max_tokens=self.max_tokens,
                    reserve=self.soft_land_reserve,
                    close=self.close_tokens,
                    close_after_nl=self.close_after_nl,
                    think_end=self.think_close_id,
                    boundary_ids=self.boundary_ids,
                    nl_ids=self.nl_ids,
                    ends=self.eos_ids,
                    two_stage=self.soft_land_two_stage and bool(self.warn_tokens),
                    adaptive=self.soft_land_adaptive,
                    warn=self.warn_tokens,
                    warn_after_nl=self.warn_after_nl,
                )
            if self.overthink_guard:
                self._loop_guard = OverthinkLoopGuard(
                    close=self.close_tokens,
                    close_after_nl=self.close_after_nl,
                    think_end=self.think_close_id,
                    ends=self.eos_ids,
                    boundary_ids=self.boundary_ids,
                    nl_ids=self.nl_ids,
                    non_alpha_ids=self.non_alpha_ids,
                    prompt_ids=prompt_ids,
                    loop_pivot=self.loop_pivot and bool(self.pivot_tokens),
                    pivot=self.pivot_tokens,
                    pivot_after_nl=self.pivot_after_nl,
                    max_tokens=self.max_tokens,
                    reserve=eff_res,
                )
        if self._phase.had_think and self.answer_loop_guard and self.eos_ids:
            self._ans_guard = AnswerLoopGuard(
                think_end=self.think_close_id,
                eos_id=self.eos_ids[0],
                ends=self.eos_ids,
                boundary_ids=self.boundary_ids,
                non_alpha_ids=self.non_alpha_ids,
                dsml_id=self.dsml_id,
                prompt_ids=prompt_ids,
                already_in_answer=(self._phase.had_think and not self._phase.think_open),
            )

    def _ingest_new_tokens(self, past_ids: Sequence[int]) -> None:
        assert self._phase is not None
        while self._seen_past < len(past_ids):
            tok = int(past_ids[self._seen_past])
            self._seen_past += 1
            self._phase.observe(tok)
            was_forced = self._forcing_steps_left > 0
            if was_forced:
                self._forcing_steps_left -= 1
            if not was_forced and not self._forced_queue:
                if self._loop_guard is not None and self._loop_guard.watching:
                    cut = self._loop_guard.cut([tok])
                    if cut is not None and cut[0] >= 1:
                        self._enqueue_forced(cut[1])
                if not self._forced_queue and self._soft_gate is not None and self._soft_gate.open:
                    cut = self._soft_gate.cut([tok])
                    if cut is not None and cut[0] >= 1:
                        # Update expected_stage2_pos relative to post-observe(tok) count (count + 1)
                        self._enqueue_forced(cut[1])
                if not self._forced_queue and self._ans_guard is not None:
                    cut = self._ans_guard.cut([tok])
                    if cut is not None:
                        self._enqueue_forced(cut[1])
            if self._loop_guard is not None:
                self._loop_guard.observe(tok)
            if self._soft_gate is not None:
                self._soft_gate.observe(tok)
            if self._ans_guard is not None:
                self._ans_guard.observe(tok)

    def _check_presample_hard_limits(self) -> None:
        """Check exact ``at == 0`` hard limits BEFORE sampling the next token so there is zero off-by-one."""
        if self._forced_queue:
            return
        if self._loop_guard is not None and self._loop_guard.watching and self._loop_guard.pivoted:
            post_next = (len(self._loop_guard.tokens) + 1) - self._loop_guard.pivot_at
            if post_next >= self._loop_guard.pivot_window:
                self._enqueue_forced(self.close_tokens)
                return
        sg = self._soft_gate
        if sg is not None and sg.open and not sg.forced_close and sg.hard_cut > 0:
            next_pos = sg.count + 1
            if sg.use_stage1 and sg.stage == 0 and next_pos >= sg.stage1_hard:
                self._enqueue_forced(self.warn_tokens)
                return
            if next_pos >= sg.hard_cut:
                sg._expected_stage2_pos = sg._stage2_pos(0, self.close_tokens)
                self._enqueue_forced(self.close_tokens)
                return

    def _process_single(self, prompt_ids: Sequence[int], past_ids: Sequence[int], logits: torch.Tensor) -> torch.Tensor:
        self._ensure_init(prompt_ids)
        self._ingest_new_tokens(past_ids)
        assert self._phase is not None
        self._check_presample_hard_limits()

        # 1. Forced cue / </think> / EOS token injection
        if self._forced_queue:
            forced_id = self._forced_queue.pop(0)
            out = torch.full_like(logits, float("-inf"))
            out[..., forced_id] = 0.0
            return out

        out = logits
        cloned = False

        # 2. Pre-sampling premature-EOS masking inside open <think> when in Stage-1 / Stage-2 / Pivot protection zone
        if self._phase.think_open and self.eos_ids:
            block_eos = False
            if self._soft_gate is not None and self._soft_gate.in_eos_intercept_zone():
                block_eos = True
            elif self._loop_guard is not None and self._loop_guard.watching and self._loop_guard.pivoted:
                block_eos = True
            if block_eos:
                cand = out.clone()
                vocab = cand.shape[-1]
                for eid in self.eos_ids:
                    if 0 <= eid < vocab:
                        cand[..., eid] = float("-inf")
                if torch.isfinite(cand).any():
                    out = cand
                    cloned = True

        # 3. Phase-aware Top-n*sigma tail masking (strictly 0-ULP untouched when had_think is False!)
        ns = self._phase.effective_nsigma(
            self.base_temperature, self.nsigma_think, self.nsigma_ans, self.answer_temp
        )
        if ns > 0.0:
            out = apply_top_nsigma_logits(out, ns)
            cloned = True

        # 4. Optional Phase-split temperature rescaling (fp16-safe max-shifted scaling & exact greedy at T<=0)
        eff_t = self._phase.effective_temperature(self.base_temperature, self.answer_temp)
        if self.base_temperature > 0.0 and eff_t != self.base_temperature:
            if eff_t <= 0.0:
                best_idx = torch.argmax(out, dim=-1, keepdim=True)
                greedy_out = torch.full_like(out, float("-inf"))
                greedy_out.scatter_(-1, best_idx, 0.0)
                return greedy_out
            scale = self.base_temperature / eff_t
            work = out.float() if out.dtype in (torch.float16, torch.bfloat16) else (out if cloned else out.clone())
            row_max = torch.amax(work, dim=-1, keepdim=True)
            row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
            scaled = (work - row_max) * scale
            out = scaled.to(dtype=out.dtype) if scaled.dtype != out.dtype else scaled
        return out

    def __call__(self, *args) -> torch.Tensor:
        # vLLM signature: (prompt_tokens_ids, past_tokens_ids, logits)
        if len(args) == 3:
            prompt_ids, past_ids, logits = args
            return self._process_single(prompt_ids, past_ids, logits)
        # HuggingFace transformers signature: (input_ids [1, S], scores [1, V])
        if len(args) == 2:
            input_ids, scores = args
            if input_ids.shape[0] != 1:
                raise ValueError("Stateful DSV41IQLogitsProcessor requires batch_size=1 per instance in HF generate")
            seq = input_ids[0].tolist()
            if not self._initialized:
                self._prompt_len = len(seq)
            p_len = getattr(self, "_prompt_len", len(seq))
            return self._process_single(seq[:p_len], seq[p_len:], scores)
        raise TypeError(f"Unexpected DSV41IQLogitsProcessor call signature with {len(args)} arguments")
