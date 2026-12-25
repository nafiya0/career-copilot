import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError
from copilot.config import AppConfig
from .llm_resilience import complete_full, LLMUnavailable

CACHE_VERSION = "v1"


class CacheMissError(RuntimeError):
    """Raised in read_only cache mode when a prompt is not cached."""


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cache_hit: bool
    latency_ms: int
    original_latency_ms: int


class LLMClient:
    def __init__(self, cfg: AppConfig):
        if not cfg.llm_api_key:
            raise ValueError("LLM_API_KEY is missing. Set it in your .env file.")
        self.cfg = cfg
        self.model = (
            getattr(cfg, "llm_model", None)
            or getattr(cfg, "model", None)
            or os.getenv("LLM_MODEL")
            or "gemini-3.5-flash"
        )
        from dotenv import load_dotenv
        load_dotenv(override=False)

        self.fallback_models = tuple(
            m.strip()
            for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",")
            if m.strip()
)
        self.client = OpenAI(
            api_key=cfg.llm_api_key,
            base_url=cfg.llm_base_url,
            timeout=cfg.llm_timeout_seconds,
        )

    def _cache_key(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        response_format: dict | None,
        max_tokens: int,
    ) -> str:
        blob = json.dumps(
            {
                "v": CACHE_VERSION,
                "provider": self.cfg.llm_provider,
                "base_url": self.cfg.llm_base_url,
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _call_with_backoff(
        self,
        model: str,
        messages: list[dict],
        temperature: float,
        response_format: dict | None,
        max_tokens: int,
        max_retries: int = 3,
    ):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        for attempt in range(max_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except (RateLimitError, APITimeoutError, APIConnectionError):
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def complete(self, messages, *, max_tokens=4096, temperature=0.2, **kw):
        reply = complete_full(
            self.client,
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            fallback_models=self.fallback_models,
            **kw,
        )
        return reply.text