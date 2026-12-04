"""
Concise resilient LLM router with rate-limit retry/fallback
and resource-exhaustion immediate fallback + cooldown.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from config import GEMINI_MODEL, GOOGLE_API_KEY, GROQ_API_KEY, GROQ_MODEL


class AllLLMsFailedError(RuntimeError):
    """Raised when every provider/model in the fallback chain fails."""

@dataclass(frozen=True)
class ProviderSpec:
    provider: str  # "groq" or "gemini"
    model: str
    temperature: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass
class LLMResult:
    content: str
    provider: str
    model: str
    fallbacks_used: int = 0
    latency_ms: float = 0.0


@dataclass
class LLMStats:
    total_calls: int = 0
    retries: int = 0
    fallbacks: int = 0
    provider_usage: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "retries": self.retries,
            "fallbacks": self.fallbacks,
            "provider_usage": dict(self.provider_usage),
        }


def _is_resource_exhausted(error: Exception) -> bool:
    msg = str(error).lower()
    return any(
        t in msg
        for t in ("resource_exhausted", "resource exhausted", "quota exceeded", "insufficient_quota", "daily limit")
    )


def _is_rate_limit(error: Exception) -> bool:
    msg = str(error).lower()
    return any(t in msg for t in ("429", "rate limit", "rate_limit", "too many requests"))


def extract_json_payload(raw_text: str, default: Any = None) -> Any:
    if not raw_text or not raw_text.strip():
        return default
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(re.sub(r",\s*([}\]])", r"\1", match.group(1)))
            except json.JSONDecodeError:
                pass
    return default


def _build_client(spec: ProviderSpec) -> Any:
    if spec.provider == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is not set.")
        from langchain_groq import ChatGroq
        return ChatGroq(model=spec.model, api_key=GROQ_API_KEY, temperature=spec.temperature)
    if spec.provider == "gemini":
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is not set.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=spec.model, google_api_key=GOOGLE_API_KEY, temperature=spec.temperature)
    raise ValueError(f"Unsupported provider: {spec.provider}")


class ResilientLLM:
    """Routes LLM calls through a fallback chain on rate limits and resource exhaustion."""

    def __init__(
        self,
        chain: Sequence[ProviderSpec],
        max_retries_per_model: int = 2,
        base_delay: float = 1.5,
        rate_limit_cooldown: float = 45.0,
        exhausted_cooldown: float = 300.0,
        client_factory: Optional[Callable[[ProviderSpec], Any]] = None,
    ):
        self.chain = list(chain)
        self.max_retries_per_model = max_retries_per_model
        self.base_delay = base_delay
        self.rate_limit_cooldown = rate_limit_cooldown
        self.exhausted_cooldown = exhausted_cooldown
        self._client_factory = client_factory or _build_client
        self._clients: Dict[str, Any] = {}
        self._cooldown_until: Dict[str, float] = {}
        self.stats = LLMStats()

    def _in_cooldown(self, key: str) -> bool:
        return time.monotonic() < self._cooldown_until.get(key, 0.0)

    def invoke_with_metadata(self, prompt: str) -> LLMResult:
        start = time.perf_counter()
        self.stats.total_calls += 1

        ordered = [s for s in self.chain if not self._in_cooldown(s.key)] + [
            s for s in self.chain if self._in_cooldown(s.key)
        ]
        errors: List[str] = []

        for idx, spec in enumerate(ordered):
            if idx > 0:
                self.stats.fallbacks += 1
            try:
                if spec.key not in self._clients:
                    self._clients[spec.key] = self._client_factory(spec)
                client = self._clients[spec.key]
            except Exception as exc:
                errors.append(f"{spec.key}: {exc}")
                continue

            for attempt in range(self.max_retries_per_model + 1):
                try:
                    raw = getattr(client.invoke(prompt), "content", "")
                    text = (
                        "".join(i.get("text", "") if isinstance(i, dict) else str(i) for i in raw)
                        if isinstance(raw, list)
                        else str(raw or "")
                    ).strip()
                    if not text:
                        raise ValueError("Empty LLM response")

                    self.stats.provider_usage[spec.key] = self.stats.provider_usage.get(spec.key, 0) + 1
                    return LLMResult(
                        content=text,
                        provider=spec.provider,
                        model=spec.model,
                        fallbacks_used=idx,
                        latency_ms=(time.perf_counter() - start) * 1000.0,
                    )
                except Exception as exc:
                    errors.append(f"{spec.key}: {exc}")
                    if _is_resource_exhausted(exc):
                        self._cooldown_until[spec.key] = time.monotonic() + self.exhausted_cooldown
                        break
                    if _is_rate_limit(exc) and attempt < self.max_retries_per_model:
                        self.stats.retries += 1
                        time.sleep(min(self.base_delay * (2**attempt), 10.0) + random.uniform(0.05, 0.3))
                        continue
                    if _is_rate_limit(exc):
                        self._cooldown_until[spec.key] = time.monotonic() + self.rate_limit_cooldown
                    break

        raise AllLLMsFailedError("All LLM providers/models failed: " + "; ".join(errors[-3:]))

    def invoke(self, prompt: str) -> str:
        return self.invoke_with_metadata(prompt).content

    def invoke_json(self, prompt: str, default: Any = None) -> Any:
        parsed = extract_json_payload(self.invoke(prompt), default=None)
        return parsed if parsed is not None else default


_generation_llm: Optional[ResilientLLM] = None
_extraction_llm: Optional[ResilientLLM] = None
_eval_llm: Optional[ResilientLLM] = None


def get_generation_llm() -> ResilientLLM:
    global _generation_llm
    if _generation_llm is None:
        _generation_llm = ResilientLLM([
            ProviderSpec("groq", GROQ_MODEL),
            ProviderSpec("groq", "openai/gpt-oss-20b"),
            ProviderSpec("gemini", GEMINI_MODEL),
            ProviderSpec("gemini", "gemini-2.0-flash"),
        ])
    return _generation_llm


def get_extraction_llm() -> ResilientLLM:
    global _extraction_llm
    if _extraction_llm is None:
        _extraction_llm = ResilientLLM([
            ProviderSpec("gemini", GEMINI_MODEL),
            ProviderSpec("gemini", "gemini-2.0-flash"),
            ProviderSpec("groq", "openai/gpt-oss-120b"),
            ProviderSpec("groq", "openai/gpt-oss-20b"),
        ])
    return _extraction_llm


def get_eval_llm() -> ResilientLLM:
    global _eval_llm
    if _eval_llm is None:
        _eval_llm = ResilientLLM([
            ProviderSpec("gemini", GEMINI_MODEL),
            ProviderSpec("groq", "openai/gpt-oss-120b"),
            ProviderSpec("groq", "openai/gpt-oss-20b"),
        ])
    return _eval_llm
