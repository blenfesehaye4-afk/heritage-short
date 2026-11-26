"""Gemini API key pool with automatic rotation and exponential backoff on 429/quota errors."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")

_QUOTA_SUBSTRINGS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
)

_TRANSIENT_SUBSTRINGS = (
    "503",
    "502",
    "504",
    "unavailable",
    "high demand",
    "overloaded",
    "temporarily",
)


class QuotaExhaustedError(RuntimeError):
    """Raised when all retries across the API key pool fail due to rate/quota limits."""


def load_gemini_keys_from_env() -> list[str]:
    """Read comma-separated GEMINI_API_KEYS, falling back to single GEMINI_API_KEY."""
    raw = os.environ.get("GEMINI_API_KEYS", "").strip()
    if not raw:
        raw = os.environ.get("GEMINI_API_KEY", "").strip()
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def is_quota_error(exc: BaseException) -> bool:
    """Return True if an exception represents an HTTP 429, RESOURCE_EXHAUSTED, or quota error."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True

    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 429:
        return True

    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _QUOTA_SUBSTRINGS)


def is_transient_server_error(exc: BaseException) -> bool:
    """Return True if an exception represents a transient 502/503/504 UNAVAILABLE error."""
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if val in (502, 503, 504) or str(val) in ("502", "503", "504"):
            return True

    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in (502, 503, 504):
        return True

    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _TRANSIENT_SUBSTRINGS)


class ApiKeyPool:
    """Thread-safe pool of Gemini API keys with automatic 429 rotation and backoff."""

    def __init__(
        self,
        keys: Sequence[str] | None = None,
        *,
        base_delay: float = 1.0,
        max_delay: float = 32.0,
        max_retries: int | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        if keys is None:
            resolved = load_gemini_keys_from_env()
        else:
            resolved = [k.strip() for k in keys if k and k.strip()]

        if not resolved:
            raise ValueError(
                "No Gemini API keys configured. Set GEMINI_API_KEYS or GEMINI_API_KEY."
            )

        self._keys: tuple[str, ...] = tuple(resolved)
        self._current_index: int = 0
        self._lock = threading.Lock()
        self.base_delay = float(base_delay)
        self.max_delay = float(max_delay)
        self.max_retries = (
            max(len(self._keys) * 2, 4) if max_retries is None else int(max_retries)
        )
        self._sleep_fn = sleep_fn
        self._logger = logger or logging.getLogger(__name__)

    @property
    def slot_count(self) -> int:
        """Return the number of configured key slots."""
        return len(self._keys)

    @property
    def current_slot(self) -> int:
        """Return the active key slot index without exposing the key value."""
        with self._lock:
            return self._current_index

    def redact(self, text: str) -> str:
        """Scrub all configured API keys from arbitrary text before logging or raising."""
        sanitized = text
        for key in sorted(self._keys, key=len, reverse=True):
            if key:
                sanitized = sanitized.replace(key, "[REDACTED_KEY]")
        return sanitized

    def _acquire_slot(self) -> tuple[int, str]:
        with self._lock:
            slot = self._current_index
            return slot, self._keys[slot]

    def _rotate_from(self, failed_slot: int) -> int:
        with self._lock:
            if self._current_index == failed_slot:
                self._current_index = (failed_slot + 1) % len(self._keys)
            return self._current_index

    def execute(self, fn: Callable[[str], T]) -> tuple[T, int]:
        """Execute ``fn(api_key)``, rotating keys with exponential backoff on quota/503 errors.

        Returns:
            A tuple ``(result, key_slot_index)`` identifying which slot succeeded.
        """
        last_exc: BaseException | None = None
        saw_quota = False
        for attempt in range(self.max_retries + 1):
            slot, api_key = self._acquire_slot()
            try:
                result = fn(api_key)
                return result, slot
            except Exception as exc:  # noqa: BLE001
                quota_err = is_quota_error(exc)
                transient_err = is_transient_server_error(exc)
                if not (quota_err or transient_err):
                    raise

                last_exc = exc
                saw_quota = saw_quota or quota_err
                next_slot = self._rotate_from(slot) if quota_err else slot
                redacted_err = self.redact(str(exc))

                if attempt >= self.max_retries:
                    self._logger.error(
                        "Retries exhausted after %d attempts (last_key_slot=%d): %s",
                        attempt + 1,
                        slot,
                        redacted_err,
                    )
                    break

                delay = min(self.max_delay, self.base_delay * (2**attempt))
                self._logger.warning(
                    "%s on key_slot=%d; next key_slot=%d after %.2fs (%s)",
                    "Rate limit" if quota_err else "Transient server error",
                    slot,
                    next_slot,
                    delay,
                    redacted_err,
                )
                if delay > 0:
                    self._sleep_fn(delay)

        if saw_quota:
            raise QuotaExhaustedError(
                f"All {self.max_retries + 1} attempts failed due to quota/429 errors: "
                f"{self.redact(str(last_exc))}"
            ) from last_exc
        assert last_exc is not None
        raise last_exc

    def __repr__(self) -> str:
        return f"ApiKeyPool(slot_count={self.slot_count}, current_slot={self.current_slot})"
