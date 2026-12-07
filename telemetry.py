"""
telemetry.py
------------
Lightweight API call, token usage, client reuse, and latency percentile utilities
for Milestone 8 benchmarking.

Uses Python's contextvars so existing generator, critic, and refiner functions
preserve their exact signatures and return types while automatically reporting
API calls and Gemini usage metadata whenever a benchmark tracker is active.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import re
import time
from typing import Any
from dotenv import load_dotenv
from google import genai

load_dotenv()

_ROLES = ("generator", "critic", "refiner")
_active_tracker: ContextVar["UsageTracker | None"] = ContextVar("active_usage_tracker", default=None)


def _safe_int(value: Any) -> int:
    """Returns value if it is a plain int (not bool), else 0."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


class UsageTracker:
    """Tracks per-role LLM API call counts and token usage."""

    def __init__(self):
        self.rate_limit_wait_ms: float = 0.0
        self.by_role: dict[str, dict[str, int]] = {
            role: {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
            for role in _ROLES
        }

    def _ensure_role(self, role: str) -> dict[str, int]:
        if role not in self.by_role:
            self.by_role[role] = {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        return self.by_role[role]

    def record_call(self, role: str) -> None:
        """Records one API invocation attempt for the specified role."""
        bucket = self._ensure_role(role)
        bucket["calls"] += 1

    def record_response(self, role: str, response: Any) -> None:
        """Extracts token counts from a Gemini GenerateContentResponse if available."""
        bucket = self._ensure_role(role)
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return

        prompt_tokens = _safe_int(getattr(meta, "prompt_token_count", 0))
        completion_tokens = _safe_int(getattr(meta, "candidates_token_count", 0))
        total_tokens = _safe_int(getattr(meta, "total_token_count", 0))
        if total_tokens == 0 and (prompt_tokens > 0 or completion_tokens > 0):
            total_tokens = prompt_tokens + completion_tokens

        bucket["prompt_tokens"] += prompt_tokens
        bucket["completion_tokens"] += completion_tokens
        bucket["total_tokens"] += total_tokens

    def summary(self) -> dict[str, Any]:
        """Returns aggregated API call and token counts across roles."""
        total_calls = sum(b["calls"] for b in self.by_role.values())
        prompt_tokens = sum(b["prompt_tokens"] for b in self.by_role.values())
        completion_tokens = sum(b["completion_tokens"] for b in self.by_role.values())
        total_tokens = sum(b["total_tokens"] for b in self.by_role.values())

        return {
            "generator_calls": self.by_role["generator"]["calls"],
            "critic_calls": self.by_role["critic"]["calls"],
            "refiner_calls": self.by_role["refiner"]["calls"],
            "total_calls": total_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "rate_limit_wait_ms": self.rate_limit_wait_ms,
            "by_role": {role: dict(stats) for role, stats in self.by_role.items()},
        }


@contextmanager
def track_usage():
    """Context manager enabling UsageTracker collection for the current context."""
    tracker = UsageTracker()
    token = _active_tracker.set(tracker)
    try:
        yield tracker
    finally:
        _active_tracker.reset(token)


def record_llm_call(role: str) -> None:
    """Records an API call if a UsageTracker is currently active."""
    tracker = _active_tracker.get()
    if tracker is not None:
        tracker.record_call(role)


def record_llm_response(role: str, response: Any) -> None:
    """Records token usage from an API response if a UsageTracker is active."""
    tracker = _active_tracker.get()
    if tracker is not None:
        tracker.record_response(role, response)


def record_rate_limit_wait(wait_ms: float) -> None:
    """Records rate-limit pacing sleep time so benchmarks can exclude quota throttling from execution latency."""
    tracker = _active_tracker.get()
    if tracker is not None and wait_ms > 0:
        tracker.rate_limit_wait_ms += wait_ms


class _RateLimitedModelsProxy:
    """Proxy for client.models providing RPM pacing and transient 429/503 retry."""

    def __init__(self, models_obj: Any, min_interval_sec: float, max_retries: int = 3):
        self._models = models_obj
        self._min_interval_sec = min_interval_sec
        self._max_retries = max_retries
        self._last_call_ts = 0.0

    def _pace(self) -> None:
        if self._min_interval_sec <= 0:
            return
        now = time.perf_counter()
        elapsed = now - self._last_call_ts
        if self._last_call_ts > 0 and elapsed < self._min_interval_sec:
            sleep_sec = self._min_interval_sec - elapsed
            time.sleep(sleep_sec)
            record_rate_limit_wait(sleep_sec * 1000.0)
        self._last_call_ts = time.perf_counter()

    def _extract_retry_delay(self, error_text: str, attempt: int) -> float:
        match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", error_text, re.IGNORECASE)
        if match:
            return float(match.group(1)) + 1.0
        return min(60.0, 5.0 * (attempt + 1))

    def generate_content(self, *args, **kwargs):
        last_exc = None
        for attempt in range(self._max_retries + 1):
            self._pace()
            try:
                return self._models.generate_content(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                err_str = str(exc)
                is_transient = ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "503" in err_str or "UNAVAILABLE" in err_str)
                if not is_transient or attempt >= self._max_retries:
                    raise
                delay_sec = self._extract_retry_delay(err_str, attempt)
                time.sleep(delay_sec)
                record_rate_limit_wait(delay_sec * 1000.0)
        raise last_exc


class RateLimitedClient:
    """Lightweight wrapper around genai.Client that respects free-tier RPM limits."""

    def __init__(self, base_client: Any, max_rpm: int = 14, max_retries: int = 3):
        self._base_client = base_client
        min_interval = 60.0 / max_rpm if max_rpm > 0 else 0.0
        self.models = _RateLimitedModelsProxy(
            base_client.models,
            min_interval_sec=min_interval,
            max_retries=max_retries,
        )


def create_shared_client(max_rpm: int = 0) -> Any:
    """
    Creates a single reusable Gemini client using GEMINI_API_KEY from the environment.
    If max_rpm > 0, wraps it in RateLimitedClient to stay within free-tier quotas.
    Returns None safely if the key is missing or client initialization fails.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        client = genai.Client(api_key=api_key)
        if max_rpm > 0:
            return RateLimitedClient(client, max_rpm=max_rpm)
        return client
    except Exception:
        return None


def compute_percentile(values: list[float], percentile: float) -> float:
    """
    Computes the given percentile (0-100) using linear interpolation.
    Returns 0.0 when values is empty.
    """
    if not values:
        return 0.0
    sorted_vals = sorted(float(v) for v in values)
    if len(sorted_vals) == 1:
        return sorted_vals[0]

    rank = (percentile / 100.0) * (len(sorted_vals) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_vals) - 1)
    fraction = rank - lower
    return sorted_vals[lower] + fraction * (sorted_vals[upper] - sorted_vals[lower])
