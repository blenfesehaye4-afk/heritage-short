"""SHA-256 content-addressed stage cache with .meta.json sidecars."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class CacheResult:
    """Outcome of resolving a cached stage output."""

    output_path: Path
    cache_hit: bool
    input_hash: str
    meta_path: Path
    meta: dict[str, Any]


def _sha256_file(path: Path) -> str:
    """Return hex SHA-256 of a file's bytes, or 'missing' if not found."""
    if not path.is_file():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StageCache:
    """Content-addressed SHA-256 cache per (stage, shot_id) using .meta.json sidecars."""

    @staticmethod
    def meta_path_for(output_path: Path | str) -> Path:
        """Return the sidecar metadata path for a given output artifact."""
        out = Path(output_path)
        return Path(f"{out}.meta.json")

    @staticmethod
    def compute_hash(
        stage: str,
        shot_id: str,
        inputs: Any,
        file_deps: Sequence[Path | str] | None = None,
    ) -> str:
        """Compute a deterministic SHA-256 hash for a stage, shot_id, inputs, and file deps."""
        deps_payload: list[dict[str, str]] = []
        if file_deps:
            for dep in file_deps:
                dep_path = Path(dep)
                deps_payload.append(
                    {
                        "path": dep_path.as_posix(),
                        "sha256": _sha256_file(dep_path),
                    }
                )

        payload = {
            "stage": stage,
            "shot_id": shot_id,
            "inputs": inputs,
            "file_deps": deps_payload,
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def check(
        self,
        stage: str,
        shot_id: str,
        output_path: Path | str,
        inputs: Any,
        file_deps: Sequence[Path | str] | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        """Check whether output_path exists and its .meta.json sidecar matches the input hash."""
        out = Path(output_path)
        meta_path = self.meta_path_for(out)
        input_hash = self.compute_hash(stage, shot_id, inputs, file_deps=file_deps)

        if not out.is_file() or not meta_path.is_file():
            return False, input_hash, None

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, input_hash, None

        if (
            meta.get("stage") == stage
            and meta.get("shot_id") == shot_id
            and meta.get("input_hash") == input_hash
        ):
            return True, input_hash, meta

        return False, input_hash, None

    def write_meta(
        self,
        stage: str,
        shot_id: str,
        output_path: Path | str,
        input_hash: str,
        extra: dict[str, Any] | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Persist a .meta.json sidecar alongside output_path."""
        out = Path(output_path)
        meta_path = self.meta_path_for(out)
        meta: dict[str, Any] = {
            "stage": stage,
            "shot_id": shot_id,
            "input_hash": input_hash,
            "output_path": out.as_posix(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            meta["extra"] = extra

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(
            json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return meta_path, meta

    def get_or_create(
        self,
        stage: str,
        shot_id: str,
        output_path: Path | str,
        inputs: Any,
        producer_fn: Callable[[Path], Any],
        file_deps: Sequence[Path | str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> CacheResult:
        """Return cached artifact on hit, or run producer_fn(output_path) and save .meta.json."""
        out = Path(output_path)
        meta_path = self.meta_path_for(out)
        hit, input_hash, meta = self.check(
            stage=stage,
            shot_id=shot_id,
            output_path=out,
            inputs=inputs,
            file_deps=file_deps,
        )
        if hit and meta is not None:
            return CacheResult(
                output_path=out,
                cache_hit=True,
                input_hash=input_hash,
                meta_path=meta_path,
                meta=meta,
            )

        out.parent.mkdir(parents=True, exist_ok=True)
        producer_fn(out)
        if not out.is_file():
            raise FileNotFoundError(
                f"Producer for ({stage}, {shot_id}) did not create output file: {out}"
            )

        saved_meta_path, saved_meta = self.write_meta(
            stage=stage,
            shot_id=shot_id,
            output_path=out,
            input_hash=input_hash,
            extra=extra_meta,
        )
        return CacheResult(
            output_path=out,
            cache_hit=False,
            input_hash=input_hash,
            meta_path=saved_meta_path,
            meta=saved_meta,
        )
