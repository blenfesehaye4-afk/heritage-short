"""Merge Kaggle GPU JSONL logs into runs.jsonl without duplicating imported entries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from pipeline.config import MUSIC_DIR, RUNS_LOG_PATH, SHOTS_WAN_DIR
from pipeline.logger import RunLogger

DEFAULT_KAGGLE_LOGS: tuple[Path, ...] = (
    SHOTS_WAN_DIR / "kaggle_runs.jsonl",
    MUSIC_DIR / "kaggle_music_runs.jsonl",
)


def _record_fingerprint(record: dict[str, Any]) -> str:
    """Create a deterministic deduplication key for a JSONL telemetry entry."""
    key_fields = {
        "timestamp": record.get("timestamp"),
        "stage": record.get("stage"),
        "shot_id": record.get("shot_id"),
        "model": record.get("model"),
        "seed": record.get("seed"),
        "latency_s": round(float(record.get("latency_s", 0.0)), 4),
        "gpu_minutes": round(float(record.get("gpu_minutes", 0.0)), 6),
        "status": record.get("status"),
    }
    return json.dumps(key_fields, sort_keys=True, ensure_ascii=False)


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def merge_kaggle_logs(
    source_paths: Sequence[Path | str] | None = None,
    *,
    runs_log_path: Path | str = RUNS_LOG_PATH,
) -> dict[str, int]:
    """Merge records from Kaggle JSONL logs into runs.jsonl, skipping duplicates."""
    target_path = Path(runs_log_path)
    sources = [Path(p) for p in (source_paths if source_paths is not None else DEFAULT_KAGGLE_LOGS)]

    existing_records = _load_jsonl_records(target_path)
    seen_fingerprints = {_record_fingerprint(rec) for rec in existing_records}

    run_logger = RunLogger(log_path=target_path)
    imported = 0
    skipped = 0

    for src in sources:
        if not src.is_file():
            continue
        for rec in _load_jsonl_records(src):
            fp = _record_fingerprint(rec)
            if fp in seen_fingerprints:
                skipped += 1
                continue
            seen_fingerprints.add(fp)
            run_logger.log(
                timestamp=rec.get("timestamp"),
                stage=str(rec.get("stage", "kaggle")),
                shot_id=rec.get("shot_id"),
                model=rec.get("model"),
                params=rec.get("params") if isinstance(rec.get("params"), dict) else {},
                seed=rec.get("seed"),
                latency_s=float(rec.get("latency_s") or 0.0),
                gpu_minutes=float(rec.get("gpu_minutes") or 0.0),
                est_cost_usd=float(rec.get("est_cost_usd") or 0.0),
                key_slot=rec.get("key_slot"),
                cache_hit=bool(rec.get("cache_hit", False)),
                status=str(rec.get("status", "ok")),
                error=rec.get("error"),
            )
            imported += 1

    return {
        "imported": imported,
        "skipped": skipped,
        "total_in_runs_jsonl": len(existing_records) + imported,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.merge_logs [log1.jsonl ...]`."""
    parser = argparse.ArgumentParser(description="Merge Kaggle JSONL telemetry into runs.jsonl.")
    parser.add_argument(
        "logs",
        nargs="*",
        help="Optional Kaggle JSONL file paths (defaults to shots_wan & music Kaggle logs).",
    )
    parser.add_argument(
        "--runs-log",
        default=str(RUNS_LOG_PATH),
        help="Destination runs.jsonl path.",
    )
    args = parser.parse_args(argv)
    sources = [Path(p) for p in args.logs] if args.logs else None
    summary = merge_kaggle_logs(sources, runs_log_path=args.runs_log)
    print(
        f"Merged logs: imported={summary['imported']}, "
        f"skipped={summary['skipped']}, total={summary['total_in_runs_jsonl']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
