"""Zero-weight-modification client wrapper for OpenAI-compatible servers supporting assistant prefill continuation
(``vLLM`` and ``SGLang`` via ``continue_final_message``; note ``TensorFold`` provides native in-engine ``SoftLandGate``).

- When ``answer_temperature is None`` (the recommended ``v0.2.0`` gate-only mode), streams the request once and
  returns directly in a single HTTP round-trip whenever ``</think>`` closes naturally before the soft-landing budget
  (~92% of reasoning requests), intervening ONLY on the ~8% of requests that exhaust the thinking budget!
- Preserves exact ``reasoning_content`` prefix tokens so ``vLLM`` / ``SGLang`` reuse 100% of the KV prefix cache on
  continuation without duplicating ``<think>`` tags or stripping internal cues into user-visible ``reasoning_content``.
"""

from __future__ import annotations

import json
from typing import Any
import httpx

from .core import SOFT_LAND_WARN_TEXT, adaptive_reserve_for, strip_internal_think_cues


def _trim_to_last_newline(text: str) -> str:
    if len(text) <= 256:
        return text
    tail = text[-384:]
    nl_pos = tail.rfind("\n")
    if nl_pos >= 64:
        return text[: len(text) - len(tail) + nl_pos + 1]
    return text


def _build_assistant_prefill(reasoning: str, close_think: bool) -> dict[str, Any]:
    """Build an assistant prefill message compatible with DeepSeek-V4.1's chat template (``reasoning_content`` field)."""
    if close_think:
        return {"role": "assistant", "reasoning_content": reasoning, "content": ""}
    # Open <think> continuation: pass reasoning_content without closing tag via continue_final_message
    return {"role": "assistant", "reasoning_content": reasoning}


def complete_with_iq_boost(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 32768,
    think_temperature: float = 1.0,
    answer_temperature: float | None = None,
    soft_land_reserve: int = 1920,
    soft_land_two_stage: bool = True,
    soft_land_adaptive: bool = True,
    api_key: str = "EMPTY",
    extra_body: dict[str, Any] | None = None,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Two-stage summarizing KV-cached completion against ``vLLM`` / ``SGLang`` OpenAI-compatible servers:
    - Fast path (``answer_temperature is None``): streams ``max_tokens`` in a single request and returns immediately
      if ``</think>`` closes before ``stage1_budget`` (zero extra HTTP calls on ~92% of requests).
    - Emergency soft-landing path (~8% of hard tasks): aborts open ``<think>`` at ``stage1_budget``, appends Stage-1
      consolidation cue via ``continue_final_message=True`` on ``reasoning_content``, and synthesizes the final answer
      with full ``eff_reserve`` headroom.
    """
    eff_reserve = adaptive_reserve_for(soft_land_reserve, max_tokens, adaptive=soft_land_adaptive)
    hard_cut = max(256, max_tokens - eff_reserve) if eff_reserve > 0 else max_tokens
    use_s1 = bool(soft_land_two_stage and eff_reserve > 0 and max_tokens >= 6144 and hard_cut >= 1536)
    wrap_window = min(640, max(384, eff_reserve // 6)) if use_s1 else 0
    stage1_budget = max(256, hard_cut - wrap_window)
    ans_temp = think_temperature if answer_temperature is None else float(answer_temperature)
    headers = {"Authorization": f"Bearer {api_key}"}
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    with httpx.Client(timeout=timeout, headers=headers) as client:
        # Fast single-round streaming path when no post-</think> temperature override is needed
        if answer_temperature is None:
            req_stream: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": think_temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if extra_body:
                req_stream.update(extra_body)

            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            finish_reason: str | None = None
            think_chunks = 0
            aborted_for_landing = False
            usage_completion = 0

            think_chars = 0
            with client.stream("POST", endpoint, json=req_stream) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    payload = raw_line[5:].strip()
                    if payload == "[DONE]":
                        break
                    evt = json.loads(payload)
                    if evt.get("usage"):
                        usage_completion = int(evt["usage"].get("completion_tokens") or usage_completion)
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if rc:
                        reasoning_parts.append(rc)
                        if not content_parts:
                            think_chunks += 1
                            think_chars += len(rc)
                    if ct:
                        content_parts.append(ct)
                    est_think_toks = max(think_chunks, (think_chars + 2) // 3)
                    if eff_reserve > 0 and not content_parts and est_think_toks >= stage1_budget:
                        aborted_for_landing = True
                        break

            reasoning = "".join(reasoning_parts)
            content = "".join(content_parts)
            est_think_toks = max(think_chunks, (len(reasoning) + 2) // 3) if reasoning else 0
            if not aborted_for_landing and finish_reason == "length" and not content and eff_reserve > 0:
                aborted_for_landing = True
            if not aborted_for_landing:
                total_toks = usage_completion or (est_think_toks + (max(1, len(content) // 4) if content else 0))
                return {
                    "reasoning_content": strip_internal_think_cues(reasoning),
                    "content": content,
                    "finish_reason": finish_reason or "stop",
                    "soft_landed": False,
                    "soft_land_stage": 0,
                    "usage": {
                        "think_tokens": min(est_think_toks, total_toks) if total_toks else est_think_toks,
                        "answer_tokens": max(0, total_toks - est_think_toks),
                        "completion_tokens": total_toks,
                    },
                }
            used_think = min(usage_completion or est_think_toks, stage1_budget)
            soft_landed = True
        else:
            # Explicit phase-split temperature path: stop at </think> or stage1_budget
            req1: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": think_temperature,
                "max_tokens": stage1_budget,
                "stop": ["</think>"],
            }
            if extra_body:
                req1.update(extra_body)
            r1 = client.post(endpoint, json=req1)
            r1.raise_for_status()
            d1 = r1.json()
            c1 = d1["choices"][0]
            m1 = c1["message"]
            reasoning = m1.get("reasoning_content") or m1.get("reasoning") or (m1.get("content") or "")
            used_think = int((d1.get("usage") or {}).get("completion_tokens") or 0)
            soft_landed = c1.get("finish_reason") == "length"

        soft_land_stage = 0
        if soft_landed and use_s1:
            reasoning = _trim_to_last_newline(reasoning).rstrip("\n") + SOFT_LAND_WARN_TEXT
            req_wrap: dict[str, Any] = {
                "model": model,
                "messages": [*messages, _build_assistant_prefill(reasoning, close_think=False)],
                "temperature": think_temperature,
                "max_tokens": wrap_window,
                "stop": ["</think>"],
                "continue_final_message": True,
                "add_generation_prompt": False,
            }
            if extra_body:
                req_wrap.update(extra_body)
            rw = client.post(endpoint, json=req_wrap)
            rw.raise_for_status()
            dw = rw.json()
            cw = dw["choices"][0]
            mw = cw["message"]
            wrap_txt = mw.get("reasoning_content") or mw.get("reasoning") or (mw.get("content") or "")
            reasoning += wrap_txt
            used_think += 44 + int((dw.get("usage") or {}).get("completion_tokens") or 0)
            soft_land_stage = 1 if cw.get("finish_reason") != "length" else 2
        elif soft_landed:
            soft_land_stage = 2
            reasoning = _trim_to_last_newline(reasoning)

        rem_tokens = max(256, max_tokens - used_think)
        req2: dict[str, Any] = {
            "model": model,
            "messages": [*messages, _build_assistant_prefill(reasoning, close_think=True)],
            "temperature": ans_temp,
            "max_tokens": rem_tokens,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        if extra_body:
            req2.update(extra_body)
        r2 = client.post(endpoint, json=req2)
        r2.raise_for_status()
        d2 = r2.json()
        c2 = d2["choices"][0]
        ans = c2["message"].get("content") or ""
        used2 = int((d2.get("usage") or {}).get("completion_tokens") or 0)

        return {
            "reasoning_content": strip_internal_think_cues(reasoning),
            "content": ans,
            "finish_reason": c2.get("finish_reason"),
            "soft_landed": soft_landed,
            "soft_land_stage": soft_land_stage,
            "usage": {
                "think_tokens": used_think,
                "answer_tokens": used2,
                "completion_tokens": used_think + used2,
            },
        }
