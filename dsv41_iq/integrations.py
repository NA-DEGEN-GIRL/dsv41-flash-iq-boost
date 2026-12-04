"""Drop-in LogitsProcessor adapters for vLLM (V0/V1), SGLang, and HuggingFace ``transformers.generate``.

When wired as a per-request LogitsProcessor, this single stateful processor implements ALL THREE single-stream boosters
inside any PyTorch logit-sampling loop:
1. ``SoftLandGate`` (boundary-aligned ``</think>`` forcing before ``max_tokens`` runs out),
2. ``OverthinkLoopGuard`` (short verbatim, 512-token verbatim, and 16-gram rumination loop escape inside ``<think>``),
3. ``PhaseSplitState`` + ``apply_top_nsigma_logits`` (exploratory ``T_think`` inside ``<think>``, sharp ``T_answer``
   post-``</think>``, and ``max(z) - n_sigma * std(z)`` tail noise masking).
"""

from __future__ import annotations

from typing import Sequence
import torch

from .core import (
    DSV41_ASST_ID,
    DSV41_THINK_CLOSE_ID,
    DSV41_THINK_OPEN_ID,
    OverthinkLoopGuard,
    PhaseSplitState,
    SoftLandGate,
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
        answer_temp: float | None = 0.10,
        top_nsigma: float = 2.8,
        soft_land_reserve: int = 1920,
        overthink_guard: bool = True,
        close_tokens: Sequence[int] = (DSV41_THINK_CLOSE_ID,),
        close_after_nl: Sequence[int] | None = None,
        boundary_ids: frozenset[int] = frozenset(),
        nl_ids: frozenset[int] = frozenset(),
        eos_ids: Sequence[int] = (1,),
        asst_id: int = DSV41_ASST_ID,
        think_open_id: int = DSV41_THINK_OPEN_ID,
        think_close_id: int = DSV41_THINK_CLOSE_ID,
    ) -> None:
        self.base_temperature = float(base_temperature)
        self.answer_temp = answer_temp
        self.top_nsigma = float(top_nsigma)
        self.soft_land_reserve = int(soft_land_reserve)
        self.overthink_guard = bool(overthink_guard)
        self.close_tokens = tuple(int(x) for x in close_tokens)
        self.close_after_nl = tuple(int(x) for x in (close_after_nl or close_tokens))
        self.boundary_ids = boundary_ids
        self.nl_ids = nl_ids
        self.eos_ids = tuple(int(x) for x in eos_ids)
        self.asst_id = int(asst_id)
        self.think_open_id = int(think_open_id)
        self.think_close_id = int(think_close_id)
        self.max_tokens = int(max_tokens)

        self._initialized = False
        self._seen_past = 0
        self._forced_queue: list[int] = []
        self._phase: PhaseSplitState | None = None
        self._soft_gate: SoftLandGate | None = None
        self._loop_guard: OverthinkLoopGuard | None = None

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
                )
            if self.overthink_guard:
                self._loop_guard = OverthinkLoopGuard(
                    close=self.close_tokens,
                    close_after_nl=self.close_after_nl,
                    think_end=self.think_close_id,
                    ends=self.eos_ids,
                    boundary_ids=self.boundary_ids,
                    nl_ids=self.nl_ids,
                )

    def _ingest_new_tokens(self, past_ids: Sequence[int]) -> None:
        assert self._phase is not None
        while self._seen_past < len(past_ids):
            tok = int(past_ids[self._seen_past])
            self._seen_past += 1
            self._phase.observe(tok)
            if not self._forced_queue:
                if self._loop_guard is not None and self._loop_guard.open:
                    cut = self._loop_guard.cut([tok])
                    if cut is not None:
                        _, fix = cut
                        self._forced_queue.extend(fix)
                if not self._forced_queue and self._soft_gate is not None and self._soft_gate.open:
                    cut = self._soft_gate.cut([tok])
                    if cut is not None:
                        _, fix = cut
                        self._forced_queue.extend(fix)
            if self._loop_guard is not None:
                self._loop_guard.observe(tok)
            if self._soft_gate is not None:
                self._soft_gate.observe(tok)

    def _process_single(self, prompt_ids: Sequence[int], past_ids: Sequence[int], logits: torch.Tensor) -> torch.Tensor:
        self._ensure_init(prompt_ids)
        self._ingest_new_tokens(past_ids)
        assert self._phase is not None

        # 1. Forced close token injection (</think> sequence)
        if self._forced_queue:
            forced_id = self._forced_queue.pop(0)
            out = torch.full_like(logits, float("-inf"))
            out[..., forced_id] = 0.0
            return out

        out = logits
        # 2. Full-vocab Top-n*sigma tail masking on sampled steps
        if self.base_temperature > 0.0 and self.top_nsigma > 0.0:
            out = apply_top_nsigma_logits(out, self.top_nsigma)

        # 3. Phase-split temperature rescaling when engine applies uniform base_temperature downstream
        eff_t = self._phase.effective_temperature(self.base_temperature, self.answer_temp)
        if self.base_temperature > 0.0 and eff_t != self.base_temperature:
            scale = self.base_temperature / max(eff_t, 1e-5)
            out = out * scale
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
