import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from openai import OpenAI, RateLimitError, APITimeoutError, APIConnectionError
from copilot.config import AppConfig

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

    def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_format: dict | None = None,
        max_tokens: int = 800,
        use_cache: bool | None = None,
    ) -> LLMResult:
        chosen_model = model or self.cfg.llm_model
        if use_cache is None:
            mode = self.cfg.llm_cache_mode
        else:
            mode = "read_write" if use_cache else "off"

        key = self._cache_key(chosen_model, messages, temperature, response_format, max_tokens)
        path = Path(self.cfg.llm_cache_dir) / f"{key}.json"

        if mode != "off" and path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            return LLMResult(
                text=rec["text"],
                model=rec["model"],
                prompt_tokens=rec["prompt_tokens"],
                completion_tokens=rec["completion_tokens"],
                cache_hit=True,
                latency_ms=0,
                original_latency_ms=rec["latency_ms"],
            )

        if mode == "read_only":
            raise CacheMissError(f"Cache miss in read_only mode for key={key}")

        t0 = time.perf_counter()
        resp = self._call_with_backoff(
            chosen_model, messages, temperature, response_format, max_tokens
        )
        ms = int((time.perf_counter() - t0) * 1000)

        usage = resp.usage
        text = resp.choices[0].message.content or ""
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        if mode == "read_write":
            self.cfg.llm_cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "text": text,
                        "model": chosen_model,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "latency_ms": ms,
                    }
                ),
                encoding="utf-8",
            )

        return LLMResult(
            text=text,
            model=chosen_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_hit=False,
            latency_ms=ms,
            original_latency_ms=ms,
        )