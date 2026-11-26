"""Strict validation of storyboard.json against schema/storyboard.schema.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pipeline.config import SCHEMA_PATH, STORYBOARD_PATH


class StoryboardValidationError(ValueError):
    """Raised when a storyboard file cannot be loaded or fails schema validation."""


def load_schema(schema_path: Path | str = SCHEMA_PATH) -> dict[str, Any]:
    """Load and return the storyboard JSON Schema dictionary."""
    path = Path(schema_path)
    if not path.is_file():
        raise StoryboardValidationError(f"Schema file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StoryboardValidationError(f"Invalid JSON in schema {path}: {exc}") from exc


def _format_error_path(error: Any) -> str:
    """Render a jsonschema ValidationError path into dotted/indexed notation."""
    if not error.absolute_path:
        return "<root>"
    parts: list[str] = []
    for elem in error.absolute_path:
        if isinstance(elem, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{elem}]"
            else:
                parts.append(f"[{elem}]")
        else:
            parts.append(str(elem))
    return ".".join(parts)


def validate_storyboard_data(
    data: Any,
    schema_path: Path | str = SCHEMA_PATH,
) -> dict[str, Any]:
    """Validate an already-parsed storyboard object against the strict JSON Schema."""
    schema = load_schema(schema_path)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(data), key=lambda err: list(err.absolute_path))

    if errors:
        formatted = [f"  - {_format_error_path(err)}: {err.message}" for err in errors]
        raise StoryboardValidationError(
            "Storyboard schema validation failed:\n" + "\n".join(formatted)
        )

    # Enforce unique shot IDs so stage caching keys (stage, shot_id) never collide.
    seen_ids: set[str] = set()
    duplicates: list[str] = []
    for shot in data.get("shots", []):
        shot_id = shot["id"]
        if shot_id in seen_ids and shot_id not in duplicates:
            duplicates.append(shot_id)
        seen_ids.add(shot_id)

    if duplicates:
        raise StoryboardValidationError(
            f"Storyboard contains duplicate shot IDs: {', '.join(duplicates)}"
        )

    return data


def validate_storyboard(
    storyboard_path: Path | str = STORYBOARD_PATH,
    schema_path: Path | str = SCHEMA_PATH,
) -> dict[str, Any]:
    """Load a storyboard JSON file from disk and validate it against the schema."""
    path = Path(storyboard_path)
    if not path.is_file():
        raise StoryboardValidationError(f"Storyboard file not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StoryboardValidationError(f"Invalid JSON in storyboard {path}: {exc}") from exc

    return validate_storyboard_data(data, schema_path=schema_path)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.validate [storyboard_path]`."""
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else STORYBOARD_PATH
    try:
        data = validate_storyboard(target)
    except StoryboardValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    total_duration = sum(float(shot["duration_s"]) for shot in data["shots"])
    print(
        f"OK: {target} is valid "
        f"({len(data['shots'])} shots, {total_duration:.1f}s total, "
        f"language={data['project']['language']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
