"""One-command pipeline runner for The Heritage Short."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable

from pipeline.config import STORYBOARD_PATH, ensure_output_dirs
from pipeline.stage_assemble import run_assemble_stage
from pipeline.stage_keyframes import run_keyframes_stage
from pipeline.stage_music import run_music_stage
from pipeline.stage_narration import run_narration_stage
from pipeline.stage_radio_cut import run_radio_cut_stage
from pipeline.stage_shots import run_shots_stage
from pipeline.validate import validate_storyboard

PIPELINE_STAGES = ("narration", "keyframes", "shots", "music", "assemble")


def run_pipeline(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    from_stage: str = "narration",
    radio_only: bool = False,
    status_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Execute the full pipeline or resume from a specific stage."""
    ensure_output_dirs()
    sb_path = Path(storyboard_path)
    validate_storyboard(sb_path)

    results: dict[str, Any] = {}
    if radio_only:
        results["narration"] = run_narration_stage(sb_path)
        results["radio_cut"] = run_radio_cut_stage(sb_path)
        return results

    if from_stage not in PIPELINE_STAGES:
        raise ValueError(
            f"Invalid --from-stage '{from_stage}'. Must be one of: {', '.join(PIPELINE_STAGES)}"
        )

    start_idx = PIPELINE_STAGES.index(from_stage)
    runners = {
        "narration": run_narration_stage,
        "keyframes": run_keyframes_stage,
        "shots": run_shots_stage,
        "music": run_music_stage,
        "assemble": run_assemble_stage,
    }

    for stage_name in PIPELINE_STAGES[start_idx:]:
        print(f"[run_all] Running stage: {stage_name}")
        if stage_name == "shots" and status_callback is not None:
            results[stage_name] = run_shots_stage(sb_path, status_callback=status_callback)
        else:
            results[stage_name] = runners[stage_name](sb_path)

    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.run_all`."""
    parser = argparse.ArgumentParser(description="Run The Heritage Short end-to-end pipeline.")
    parser.add_argument(
        "storyboard",
        nargs="?",
        default=str(STORYBOARD_PATH),
        help="Path to storyboard.json (default: storyboard.json)",
    )
    parser.add_argument(
        "--from-stage",
        choices=PIPELINE_STAGES,
        default="narration",
        help="Start execution from this pipeline stage.",
    )
    parser.add_argument(
        "--radio-only",
        action="store_true",
        help="Run narration and radio cut assembly only.",
    )
    args = parser.parse_args(argv)

    run_pipeline(
        Path(args.storyboard),
        from_stage=args.from_stage,
        radio_only=args.radio_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
