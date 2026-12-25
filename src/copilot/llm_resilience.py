"""Resilient LLM calls: retry/backoff on 429/5xx, model fallback, auto-continuation on truncation."""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass

log = logging.getLogger("copilot.llm")
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
SKIP_MODEL_STATUS = {404}
RETRYABLE_NAMES = {"APIConnectionError", "APITimeoutError", "Timeout", "ConnectionError", "ReadTimeout"}
CONTINUE_PROMPT = (
    "Continue exactly where you stopped. Do not repeat anything already written. "
    "Do not add commentary. Finish the remaining content."
)


class LLMUnavailable(RuntimeError):
    """All retries and fallback models failed."""


@dataclass
class LLMReply:
    text: str
    finish_reason: str = "stop"
    model: str = ""
    continuations: int = 0
    truncated: bool = False


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in RETRYABLE_STATUS
    return type(exc).__name__ in RETRYABLE_NAMES


def _should_skip_model(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None and status in SKIP_MODEL_STATUS:
        return True
    return type(exc).__name__ == "NotFoundError"


def _delay(attempt: int, base: float, cap: float, exc: Exception) -> float:
    try:
        ra = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        if ra:
            return min(float(ra), cap)
    except Exception:
        pass
    return min(cap, base * (2 ** attempt)) * (0.5 + random.random() / 2)


def chat_once(
    client,
    *,
    model,
    messages,
    temperature=0.2,
    max_tokens=4096,
    max_retries=2,
    base_delay=2.0,
    max_delay=20.0,
    timeout=90.0,
    fallback_models=(),
    response_format=None,
    sleep=time.sleep,
) -> LLMReply:
    last: Exception | None = None
    candidates = [m.strip() for m in [model, *fallback_models] if m and m.strip()]
    for m in candidates:
        for attempt in range(max_retries + 1):
            try:
                kw = dict(
                    model=m,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                if response_format:
                    kw["response_format"] = response_format
                r = client.chat.completions.create(**kw)
                ch = r.choices[0]
                return LLMReply((ch.message.content or ""), (ch.finish_reason or "stop"), m)
            except Exception as e:  # noqa: BLE001
                last = e
                if _should_skip_model(e):
                    log.warning("LLM model %s not found (404); trying fallback if any", m)
                    break
                if not _is_retryable(e):
                    raise
                log.warning("LLM %s attempt %d/%d failed: %s", m, attempt + 1, max_retries, e)
                if attempt < max_retries:
                    sleep(_delay(attempt, base_delay, max_delay, e))
        else:
            log.warning("Model %s exhausted retries; trying fallback if any", m)
    raise LLMUnavailable(f"LLM unavailable after retries: {last}") from last


def _join(a: str, b: str, max_overlap: int = 200) -> str:
    """Concatenate continuation, removing accidental repeated overlap."""
    for k in range(min(max_overlap, len(a), len(b)), 10, -1):
        if a.endswith(b[:k]):
            return a + b[k:]
    return a + ("" if a.endswith((" ", "\n")) or b.startswith((" ", "\n")) else "\n") + b


def complete_full(
    client,
    *,
    model,
    messages,
    max_tokens=4096,
    max_continuations=3,
    looks_complete=None,
    **kw,
) -> LLMReply:
    """Call the LLM; if cut off (finish_reason=length or looks_complete() false) ask it to continue."""
    reply = chat_once(client, model=model, messages=messages, max_tokens=max_tokens, **kw)
    text, n = reply.text, 0
    while n < max_continuations and (
        reply.finish_reason == "length" or (looks_complete and not looks_complete(text))
    ):
        n += 1
        msgs = list(messages) + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": CONTINUE_PROMPT},
        ]
        reply = chat_once(client, model=model, messages=msgs, max_tokens=max_tokens, **kw)
        if not reply.text.strip():
            break
        text = _join(text, reply.text)
    return LLMReply(text, reply.finish_reason, reply.model, n, reply.finish_reason == "length")