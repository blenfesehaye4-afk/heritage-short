"""Music stage: resolve selected ACE-Step score or generate deterministic FFmpeg fallback."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from pipeline.cache import StageCache
from pipeline.config import (
    MUSIC_DIR,
    NARRATION_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
)
from pipeline.logger import RunLogger
from pipeline.stage_narration import DEFAULT_SAMPLE_RATE, measure_wav
from pipeline.stage_shots import load_shot_target_durations
from pipeline.validate import validate_storyboard

FALLBACK_FILENAME = "fallback_score.wav"
PLACEHOLDER_FILENAMES = frozenset({FALLBACK_FILENAME, "placeholder_drone.wav"})
TAIL_EXTRA_S = 4.0


def _sha256_file_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_selected_score(music_dir: Path) -> Path | None:
    """Return score_selected.wav or a custom non-placeholder, non-candidate .wav."""
    if not music_dir.is_dir():
        return None
    preferred = music_dir / "score_selected.wav"
    if preferred.is_file():
        return preferred
    for candidate in sorted(music_dir.glob("*.wav")):
        if (
            candidate.name not in PLACEHOLDER_FILENAMES
            and not candidate.name.startswith("score_cand_")
        ):
            return candidate
    return None

def compute_target_music_duration_s(
    storyboard: dict[str, Any],
    narration_dir: Path,
    *,
    extra_s: float = TAIL_EXTRA_S,
) -> float:
    """Compute total film duration + 4s from timings.json or storyboard shot durations."""
    shot_targets = load_shot_target_durations(storyboard, narration_dir)
    film_duration_s = sum(shot_targets.values())
    return round(max(1.0, film_duration_s + extra_s), 4)


def generate_fallback_score(
    output_path: Path,
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Deterministically generate an Ethiopian-inspired D-pentatonic ambient pad WAV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_s))
    fade_out_start = max(0.0, dur - 2.2)

    # Warm Ethiopian-inspired D-major pentatonic harmonic bed (D3, F#3, A3, B3, D4)
    # with subtle stereo detune, slow organic tremolo breathing, and gentle lowpass warmth.
    filter_graph = (
        f"sine=frequency=146.83:sample_rate={sample_rate}:duration={dur:.3f},asplit=2[d3l][d3r];"
        f"sine=frequency=185.00:sample_rate={sample_rate}:duration={dur:.3f}[fs3];"
        f"sine=frequency=220.00:sample_rate={sample_rate}:duration={dur:.3f}[a3];"
        f"sine=frequency=246.94:sample_rate={sample_rate}:duration={dur:.3f}[b3];"
        f"sine=frequency=293.66:sample_rate={sample_rate}:duration={dur:.3f}[d4];"
        "[d3l][a3][d4]amix=inputs=3:weights='0.50 0.32 0.18':normalize=0,"
        "tremolo=f=0.22:d=0.35,lowpass=f=640[left_raw];"
        "[d3r][fs3][b3]amix=inputs=3:weights='0.48 0.30 0.22':normalize=0,"
        "tremolo=f=0.18:d=0.32,lowpass=f=620[right_raw];"
        "[left_raw][right_raw]amerge=inputs=2,"
        "volume=0.15,"
        "afade=t=in:st=0:d=1.5,"
        f"afade=t=out:st={fade_out_start:.3f}:d=2.2[out]"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-filter_complex",
        filter_graph,
        "-map",
        "[out]",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg fallback music generation failed (exit {proc.returncode}):\n{proc.stderr.strip()}"
        )
    return output_path


def run_music_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    narration_dir: Path | str = NARRATION_DIR,
    music_dir: Path | str = MUSIC_DIR,
    cache: StageCache | None = None,
    logger: RunLogger | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Select ACE-Step score or generate cached FFmpeg fallback score."""
    ensure_output_dirs()
    storyboard = (
        validate_storyboard(storyboard_path)
        if validate
        else json.loads(Path(storyboard_path).read_text(encoding="utf-8"))
    )
    narr_dir = Path(narration_dir)
    mus_dir = Path(music_dir)
    mus_dir.mkdir(parents=True, exist_ok=True)

    stage_cache = cache or StageCache()
    run_logger = logger or RunLogger()

    t0 = time.perf_counter()
    selected = find_selected_score(mus_dir)
    if selected is not None:
        mode = "selected_acestep"
        model_name = "ace-step-1.5"
        output_path = selected
        try:
            score_sha = _sha256_file_hex(selected)
            cache_inputs = {
                "mode": mode,
                "score_path": selected.name,
                "score_sha256": score_sha,
            }
            hit, input_hash, _ = stage_cache.check(
                stage="music",
                shot_id="score",
                output_path=output_path,
                inputs=cache_inputs,
                file_deps=[selected],
            )
            if not hit:
                stage_cache.write_meta(
                    stage="music",
                    shot_id="score",
                    output_path=output_path,
                    input_hash=input_hash,
                    extra={"mode": mode, "source_file": selected.name},
                )
            duration_s, sample_rate, _, _ = measure_wav(output_path)
            latency_s = time.perf_counter() - t0
            run_logger.log(
                stage="music",
                shot_id="score",
                model=model_name,
                params={"mode": mode, "file": selected.name, "duration_s": round(duration_s, 4)},
                latency_s=latency_s,
                cache_hit=hit,
                status="ok",
            )
            return {
                "mode": mode,
                "score_path": output_path,
                "duration_s": duration_s,
                "sample_rate": sample_rate,
                "cache_hit": hit,
            }
        except Exception as exc:  # noqa: BLE001
            run_logger.log(
                stage="music",
                shot_id="score",
                model=model_name,
                params={"mode": mode, "file": selected.name},
                latency_s=time.perf_counter() - t0,
                cache_hit=False,
                status="error",
                error=str(exc),
            )
            raise

    mode = "fallback_temp_track"
    model_name = "ffmpeg-ambient-pad"
    output_path = mus_dir / FALLBACK_FILENAME
    target_duration_s = compute_target_music_duration_s(storyboard, narr_dir)
    music_cfg = storyboard["music"]
    cache_inputs = {
        "mode": mode,
        "target_duration_s": target_duration_s,
        "bpm": music_cfg["bpm"],
        "key": music_cfg["key"],
    }

    try:
        hit, input_hash, _ = stage_cache.check(
            stage="music",
            shot_id="score",
            output_path=output_path,
            inputs=cache_inputs,
        )
        if not hit:
            generate_fallback_score(output_path, duration_s=target_duration_s)
            stage_cache.write_meta(
                stage="music",
                shot_id="score",
                output_path=output_path,
                input_hash=input_hash,
                extra={"mode": mode, "target_duration_s": target_duration_s},
            )
        duration_s, sample_rate, _, _ = measure_wav(output_path)
        latency_s = time.perf_counter() - t0
        run_logger.log(
            stage="music",
            shot_id="score",
            model=model_name,
            params={"mode": mode, "duration_s": round(duration_s, 4)},
            latency_s=latency_s,
            cache_hit=hit,
            status="ok",
        )
        return {
            "mode": mode,
            "score_path": output_path,
            "duration_s": duration_s,
            "sample_rate": sample_rate,
            "cache_hit": hit,
        }
    except Exception as exc:  # noqa: BLE001
        run_logger.log(
            stage="music",
            shot_id="score",
            model=model_name,
            params={"mode": mode, "target_duration_s": target_duration_s},
            latency_s=time.perf_counter() - t0,
            cache_hit=False,
            status="error",
            error=str(exc),
        )
        raise


def select_music_candidate(
    candidate_index: int,
    *,
    reason: str,
    music_dir: Path | str = MUSIC_DIR,
    storyboard_path: Path | str = STORYBOARD_PATH,
    logger: RunLogger | None = None,
) -> dict[str, Any]:
    """Copy score_cand_{N}.wav to score_selected.wav and record selection rationale."""
    mus_dir = Path(music_dir)
    cand_path = mus_dir / f"score_cand_{candidate_index}.wav"
    if not cand_path.is_file():
        raise FileNotFoundError(
            f"Candidate score not found: {cand_path}. Generate 3 candidates first."
        )
    if not reason.strip():
        raise ValueError("A non-empty selection reason is required.")

    selected_path = mus_dir / "score_selected.wav"
    shutil.copy2(cand_path, selected_path)

    seed_val: int | None = None
    sb_file = Path(storyboard_path)
    if sb_file.is_file():
        sb = json.loads(sb_file.read_text(encoding="utf-8"))
        seeds = sb.get("music", {}).get("candidates_seeds", [])
        if 0 <= candidate_index - 1 < len(seeds):
            seed_val = int(seeds[candidate_index - 1])

    selection_meta = {
        "selected_candidate": candidate_index,
        "source_file": cand_path.name,
        "selected_file": selected_path.name,
        "seed": seed_val,
        "reason": reason.strip(),
        "selected_at": datetime.now(timezone.utc).isoformat(),
    }
    selection_json = mus_dir / "selection.json"
    selection_json.write_text(
        json.dumps(selection_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    run_logger = logger or RunLogger()
    run_logger.log(
        stage="music_select",
        shot_id="score",
        model="ace-step-1.5",
        params={"candidate": candidate_index, "reason": reason.strip()},
        seed=seed_val,
        latency_s=0.0,
        cache_hit=False,
        status="ok",
    )
    return selection_meta


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_music [storyboard.json]`."""
    parser = argparse.ArgumentParser(description="Resolve or select film score WAV.")
    parser.add_argument(
        "storyboard",
        nargs="?",
        default=str(STORYBOARD_PATH),
        help="Path to storyboard JSON (default: storyboard.json)",
    )
    parser.add_argument(
        "--select-candidate",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Select ACE-Step candidate 1, 2, or 3 as score_selected.wav.",
    )
    parser.add_argument(
        "--selection-reason",
        type=str,
        default="",
        help="Why this score candidate was chosen (saved to outputs/music/selection.json).",
    )
    args = parser.parse_args(argv)

    if args.select_candidate is not None:
        meta = select_music_candidate(
            args.select_candidate,
            reason=args.selection_reason or f"Selected candidate {args.select_candidate}",
            storyboard_path=Path(args.storyboard),
        )
        print(
            f"Selected {meta['source_file']} -> {meta['selected_file']} "
            f"(reason='{meta['reason']}')"
        )

    summary = run_music_stage(Path(args.storyboard))
    print(
        f"Music complete: mode={summary['mode']}, "
        f"path={summary['score_path'].as_posix()}, "
        f"duration={summary['duration_s']:.2f}s, cache_hit={summary['cache_hit']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
