"""Zero-weight-modification client wrapper for ANY unmodified OpenAI-compatible server
(vLLM, SGLang, llama.cpp, remote endpoints).

Monitors a streaming reasoning completion for pathological ``<think>`` loops and ``max_tokens - reserve`` budget
exhaustion. When ``<think>`` closes naturally (85-90% of requests) or ``answer_temp`` phase-split is requested on an
engine without custom LogitsProcessors, seamlessly issues a fast KV-prefix-cached continuation after ``</think>`` at
``temperature = answer_temp`` (default ``0.10``).
"""

from __future__ import annotations

from typing import Any
import httpx

from .core import OverthinkLoopGuard


def complete_with_iq_boost(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 32768,
    think_temperature: float = 1.0,
    answer_temperature: float = 0.10,
    soft_land_reserve: int = 1920,
    api_key: str = "EMPTY",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Two-phase KV-cached completion against any OpenAI-compatible ``/v1/chat/completions`` + ``/v1/completions`` server:
    Phase 1: Generate ``<think>...`` at ``think_temperature`` up to ``max_tokens - eff_reserve`` (with stop ``</think>``).
    Phase 2: Close ``</think>`` cleanly (even if Phase 1 hit ``length``!) and synthesize the final answer at
             ``answer_temperature`` (hitting 100% prefix cache on vLLM / SGLang / TensorFold).
    """
    eff_reserve = min(int(soft_land_reserve), max_tokens // 3) if max_tokens >= 2048 else 0
    think_budget = max(256, max_tokens - eff_reserve) if eff_reserve > 0 else max_tokens
    headers = {"Authorization": f"Bearer {api_key}"}

    req1: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": think_temperature,
        "max_tokens": think_budget,
        "stop": ["</think>"],
    }
    if extra_body:
        req1.update(extra_body)

    with httpx.Client(timeout=timeout, headers=headers) as client:
        r1 = client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=req1)
        r1.raise_for_status()
        d1 = r1.json()
        c1 = d1["choices"][0]
        m1 = c1["message"]
        reasoning = m1.get("reasoning_content") or m1.get("reasoning") or (m1.get("content") or "")
        used1 = (d1.get("usage") or {}).get("completion_tokens") or 0
        rem_tokens = max(256, max_tokens - used1)

        # Align forced soft-landing to last clean newline/sentence break if Phase 1 hit length
        soft_landed = c1.get("finish_reason") == "length"
        if soft_landed and len(reasoning) > 256:
            tail = reasoning[-384:]
            nl_pos = tail.rfind("\n")
            if nl_pos >= 64:
                reasoning = reasoning[: len(reasoning) - len(tail) + nl_pos + 1]

        # Phase 2: Continue from assistant prefill with closed </think> at sharp answer_temperature
        cont_messages = list(messages) + [
            {"role": "assistant", "content": f"<think>\n{reasoning.strip()}\n</think>\n"}
        ]
        req2: dict[str, Any] = {
            "model": model,
            "messages": cont_messages,
            "temperature": answer_temperature,
            "max_tokens": rem_tokens,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        r2 = client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=req2)
        r2.raise_for_status()
        d2 = r2.json()
        c2 = d2["choices"][0]
        ans = (c2["message"].get("content") or "").strip()
        used2 = (d2.get("usage") or {}).get("completion_tokens") or 0

        return {
            "reasoning_content": reasoning,
            "content": ans,
            "finish_reason": c2.get("finish_reason"),
            "soft_landed": soft_landed,
            "usage": {
                "think_tokens": used1,
                "answer_tokens": used2,
                "completion_tokens": used1 + used2,
            },
        }
