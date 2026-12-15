"""Retry helpers (exponential backoff + jitter) and thread-safe token/cost tracking."""

from __future__ import annotations

import functools
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

from code.config import MAX_RETRIES

F = TypeVar("F", bound=Callable[..., Any])

RETRYABLE_STATUS_CODES: set[int] = {429, 500, 502, 503, 504}
_PACER_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
DEFAULT_MIN_INTERVAL_S = float(os.getenv("GEMINI_MIN_INTERVAL_S", "4.2"))


def _pace_api_call(min_interval_s: float = DEFAULT_MIN_INTERVAL_S) -> None:
    """Thread-safe spacing between Gemini API calls to stay under 15 RPM Free Tier limits."""
    global _LAST_CALL_TS
    if min_interval_s <= 0:
        return
    with _PACER_LOCK:
        now = time.monotonic()
        wait = (_LAST_CALL_TS + min_interval_s) - now
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.monotonic()

# Estimated list USD per 1M tokens (input, output) for cost reporting
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def is_retryable_error(exc: Exception) -> bool:
    """Return True if an exception represents a transient 429, 5xx, or network/timeout error."""
    msg = str(exc).upper()
    # Daily quota exhaustion will not recover within short backoff windows
    if "PERDAY" in msg or "PER DAY LIMIT EXCEEDED" in msg:
        return False

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and val in RETRYABLE_STATUS_CODES:
            return True

    if any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "TOO MANY REQUESTS",
            "500",
            "502",
            "503",
            "504",
            "UNAVAILABLE",
            "INTERNAL",
            "BAD GATEWAY",
            "GATEWAY TIMEOUT",
            "TIMEOUT",
            "TIMED OUT",
            "CONNECTIONRESET",
            "REMOTEPROTOCOLERROR",
        )
    ):
        return True
    return False


def _extract_retry_delay_seconds(exc: Exception) -> Optional[float]:
    """Extract server-suggested retry delay in seconds from a 429 error message."""
    msg = str(exc)
    m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"'retryDelay':\s*'([0-9]+(?:\.[0-9]+)?)s'", msg)
    if m2:
        return float(m2.group(1))
    return None


def retry_with_backoff(
    max_retries: int = max(MAX_RETRIES, 7),
    base_delay: float = 2.0,
    max_delay: float = 65.0,
    jitter: float = 0.35,
) -> Callable[[F], F]:
    """Decorator applying exponential backoff + server retryDelay + jitter for Gemini API errors."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempt = 0
            while True:
                _pace_api_call()
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if attempt >= max_retries or not is_retryable_error(exc):
                        raise
                    exp_delay = min(max_delay, base_delay * (2**attempt))
                    server_delay = _extract_retry_delay_seconds(exc) or 0.0
                    base_wait = max(exp_delay, server_delay + 1.0)
                    sleep_seconds = max(
                        0.0, base_wait + random.uniform(0.0, jitter * min(base_wait, 15.0))
                    )
                    attempt += 1
                    time.sleep(sleep_seconds)

        return wrapper  # type: ignore[return-value]

    return decorator


def call_with_retry(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = max(MAX_RETRIES, 7),
    base_delay: float = 2.0,
    max_delay: float = 65.0,
    jitter: float = 0.35,
    **kwargs: Any,
) -> Any:
    """Invoke a callable with exponential backoff and jitter on retryable errors."""
    wrapped = retry_with_backoff(
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
    )(func)
    return wrapped(*args, **kwargs)


@dataclass
class ModelUsageStats:
    """Aggregated call, token, and cost counters for a single provider/model pair."""

    provider: str
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class UsageTracker:
    """Thread-safe tracker for model calls, tokens, and estimated USD costs."""

    pricing_per_1m: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICING_PER_1M)
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _stats: dict[tuple[str, str], ModelUsageStats] = field(
        default_factory=dict, init=False, repr=False
    )

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Estimate USD cost for a single call based on configured per-1M token rates."""
        in_rate, out_rate = self.pricing_per_1m.get(model, (0.0, 0.0))
        return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        provider: str = "google-genai",
        cost_usd: Optional[float] = None,
        calls: int = 1,
    ) -> None:
        """Thread-safely record model call count, token counts, and cost."""
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        call_count = max(0, int(calls))
        call_cost = (
            float(cost_usd)
            if cost_usd is not None
            else self.estimate_cost(model, in_tok, out_tok)
        )
        key = (provider, model)
        with self._lock:
            entry = self._stats.get(key)
            if entry is None:
                entry = ModelUsageStats(provider=provider, model=model)
                self._stats[key] = entry
            entry.calls += call_count
            entry.input_tokens += in_tok
            entry.output_tokens += out_tok
            entry.estimated_cost_usd += call_cost

    def record_response(
        self,
        model: str,
        response: Any,
        provider: str = "google-genai",
    ) -> tuple[int, int]:
        """Extract usage_metadata from a Gemini response object and record it."""
        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        self.record(model=model, input_tokens=in_tok, output_tokens=out_tok, provider=provider)
        return in_tok, out_tok

    def summary(self) -> dict[str, Any]:
        """Return a snapshot dict of per-model breakdowns and overall totals."""
        with self._lock:
            by_model = [
                {
                    "provider": s.provider,
                    "model": s.model,
                    "calls": s.calls,
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "total_tokens": s.total_tokens,
                    "estimated_cost_usd": round(s.estimated_cost_usd, 6),
                }
                for s in sorted(self._stats.values(), key=lambda x: (x.provider, x.model))
            ]
            total_calls = sum(s["calls"] for s in by_model)
            total_input = sum(s["input_tokens"] for s in by_model)
            total_output = sum(s["output_tokens"] for s in by_model)
            total_cost = round(sum(s["estimated_cost_usd"] for s in by_model), 6)
            return {
                "by_model": by_model,
                "total_calls": total_calls,
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "total_tokens": total_input + total_output,
                "estimated_total_cost_usd": total_cost,
            }
