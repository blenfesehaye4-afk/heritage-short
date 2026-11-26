"""Thread-safe JSONL run logger for pipeline stages (runs.jsonl)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any, Iterable

from pipeline.config import RUNS_LOG_PATH

_REGISTRY_LOCK = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _get_lock_for_path(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _REGISTRY_LOCK:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


def _collect_env_secrets() -> list[str]:
    secrets: list[str] = []
    for var in (
        "GEMINI_API_KEYS",
        "GEMINI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "KAGGLE_KEY",
        "KAGGLE_API_TOKEN",
    ):
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        if var == "GEMINI_API_KEYS":
            secrets.extend(part.strip() for part in raw.split(",") if part.strip())
        else:
            secrets.append(raw)
    return secrets


def _redact_value(value: Any, secrets: tuple[str, ...]) -> Any:
    """Recursively scrub secret strings from logged payloads."""
    if isinstance(value, str):
        out = value
        for secret in secrets:
            if len(secret) >= 4:
                out = out.replace(secret, "[REDACTED_KEY]")
        return out
    if isinstance(value, dict):
        return {k: _redact_value(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(v, secrets) for v in value]
    if isinstance(value, tuple):
        return [_redact_value(v, secrets) for v in value]
    return value


class RunLogger:
    """Thread-safe JSONL appender recording structured stage execution telemetry."""

    def __init__(
        self,
        log_path: Path | str = RUNS_LOG_PATH,
        *,
        secret_values: Iterable[str] | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self._lock = _get_lock_for_path(self.log_path)
        self._explicit_secrets = tuple(
            s.strip() for s in (secret_values or ()) if s and s.strip()
        )

    def _active_secrets(self) -> tuple[str, ...]:
        combined = set(self._explicit_secrets) | set(_collect_env_secrets())
        return tuple(sorted(combined, key=len, reverse=True))

    def log(
        self,
        *,
        stage: str,
        shot_id: str | None,
        model: str | None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        latency_s: float = 0.0,
        gpu_minutes: float = 0.0,
        est_cost_usd: float = 0.0,
        key_slot: int | None = None,
        cache_hit: bool = False,
        status: str = "ok",
        error: str | None = None,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        """Append a single structured JSONL record to runs.jsonl safely across threads."""
        secrets = self._active_secrets()
        record: dict[str, Any] = {
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "shot_id": shot_id,
            "model": _redact_value(model, secrets),
            "params": _redact_value(params or {}, secrets),
            "seed": seed,
            "latency_s": round(float(latency_s), 4),
            "gpu_minutes": round(float(gpu_minutes), 6),
            "est_cost_usd": round(float(est_cost_usd), 6),
            "key_slot": key_slot,
            "cache_hit": bool(cache_hit),
            "status": status,
            "error": _redact_value(error, secrets) if error is not None else None,
        }

        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
        return record
