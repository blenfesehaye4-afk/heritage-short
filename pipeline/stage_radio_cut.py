"""Radio Cut stage: concatenate narration WAVs with breath gaps, ducked music, and subtitles."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from typing import Any

from pipeline.config import (
    FINAL_DIR,
    MUSIC_DIR,
    NARRATION_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
)
from pipeline.logger import RunLogger
from pipeline.stage_narration import DEFAULT_SAMPLE_RATE, measure_wav
from pipeline.validate import validate_storyboard

BREATH_GAP_S = 0.35
END_TAIL_PAD_S = 0.50


def _format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    secs = total_s % 60
    mins = (total_s // 60) % 60
    hours = total_s // 3600
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg's subtitles=... filter on Windows/POSIX."""
    posix = path.resolve().as_posix()
    return posix.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run an FFmpeg command and raise a clear RuntimeError on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.strip()}"
        )
    return proc


def find_existing_music(music_dir: Path) -> Path | None:
    """Return score_selected.wav or a selected music file, ignoring placeholders and unselected candidates."""
    if not music_dir.is_dir():
        return None
    preferred = music_dir / "score_selected.wav"
    if preferred.is_file():
        return preferred
    for ext in ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.aac", "*.ogg"):
        for candidate in sorted(music_dir.glob(ext)):
            if (
                candidate.name != "placeholder_drone.wav"
                and not candidate.name.startswith("score_cand_")
            ):
                return candidate
    return None


def generate_placeholder_drone(
    output_path: Path,
    duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Synthesize a gentle ambient D-minor placeholder drone track using FFmpeg."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, duration_s)
    fade_out_start = max(0.0, dur - 1.2)
    filter_graph = (
        f"sine=frequency=146.83:sample_rate={sample_rate}:duration={dur:.3f}[d3];"
        f"sine=frequency=220.00:sample_rate={sample_rate}:duration={dur:.3f}[a3];"
        f"[d3][a3]amix=inputs=2:normalize=0,"
        f"lowpass=f=380,"
        f"volume=0.14,"
        f"afade=t=in:st=0:d=0.8,"
        f"afade=t=out:st={fade_out_start:.3f}:d=1.2[out]"
    )
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
    )
    return output_path


def build_radio_timeline(
    storyboard: dict[str, Any],
    narration_dir: Path,
    *,
    breath_gap_s: float = BREATH_GAP_S,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact per-shot timeline offsets using Python's wave module."""
    timings_path = narration_dir / "timings.json"
    timings_by_id: dict[str, dict[str, Any]] = {}
    if timings_path.is_file():
        loaded = json.loads(timings_path.read_text(encoding="utf-8"))
        for item in loaded.get("shots", []):
            timings_by_id[item["shot_id"]] = item

    segments: list[dict[str, Any]] = []
    cursor_s = 0.0
    shots = storyboard["shots"]

    for idx, shot in enumerate(shots):
        shot_id = shot["id"]
        wav_path = narration_dir / f"{shot_id}.wav"
        if not wav_path.is_file() and shot_id in timings_by_id:
            wav_path = Path(timings_by_id[shot_id]["wav_path"])
        if not wav_path.is_file():
            raise FileNotFoundError(
                f"Missing narration WAV for shot '{shot_id}': {wav_path}. "
                "Run pipeline.stage_narration first."
            )

        duration_s, sample_rate, _, _ = measure_wav(wav_path)
        start_s = cursor_s
        end_s = start_s + duration_s
        segments.append(
            {
                "shot_id": shot_id,
                "wav_path": wav_path,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": duration_s,
                "sample_rate": sample_rate,
                "subtitle_en": shot["subtitle_en"],
            }
        )
        cursor_s = end_s + (breath_gap_s if idx < len(shots) - 1 else END_TAIL_PAD_S)

    return segments, cursor_s


def write_srt_subtitles(
    segments: list[dict[str, Any]],
    srt_path: Path,
    *,
    max_line_chars: int = 42,
) -> Path:
    """Write an SRT subtitle file wrapped cleanly for compact mobile/widescreen display."""
    lines: list[str] = []
    cue_idx = 1
    for seg in segments:
        subtitle = " ".join(
            str(seg.get("subtitle_en") or seg.get("narration_text") or "").split()
        ).strip()
        if not subtitle:
            continue
        wrapped = textwrap.fill(
            subtitle,
            width=max_line_chars,
            break_long_words=False,
            break_on_hyphens=False,
        )
        start_ts = _format_srt_timestamp(seg["start_s"])
        end_ts = _format_srt_timestamp(max(seg["end_s"], seg["start_s"] + 0.2))
        lines.append(f"{cue_idx}\n{start_ts} --> {end_ts}\n{wrapped}\n")
        cue_idx += 1

    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return srt_path


def concatenate_narration_with_gaps(
    segments: list[dict[str, Any]],
    output_wav: Path,
    *,
    breath_gap_s: float = BREATH_GAP_S,
    tail_pad_s: float = END_TAIL_PAD_S,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Concatenate shot narration WAVs with natural 0.35s breath gaps via FFmpeg."""
    if not segments:
        raise ValueError("Cannot build radio cut from zero narration segments.")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["ffmpeg", "-y"]
    for seg in segments:
        cmd.extend(["-i", str(seg["wav_path"])])

    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx in range(len(segments)):
        filter_parts.append(
            f"[{idx}:a]aresample={sample_rate},"
            f"aformat=sample_fmts=s16:channel_layouts=mono[s{idx}]"
        )
        concat_inputs.append(f"[s{idx}]")
        if idx < len(segments) - 1 and breath_gap_s > 0:
            filter_parts.append(
                f"anullsrc=r={sample_rate}:cl=mono:d={breath_gap_s:.3f}[g{idx}]"
            )
            concat_inputs.append(f"[g{idx}]")
        elif idx == len(segments) - 1 and tail_pad_s > 0:
            filter_parts.append(
                f"anullsrc=r={sample_rate}:cl=mono:d={tail_pad_s:.3f}[tail]"
            )
            concat_inputs.append("[tail]")

    n_clips = len(concat_inputs)
    filter_parts.append(f"{''.join(concat_inputs)}concat=n={n_clips}:v=0:a=1[narr_out]")
    filter_complex = ";".join(filter_parts)

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[narr_out]",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    _run_ffmpeg(cmd)
    return output_wav


def render_radio_cut_video(
    *,
    narration_wav: Path,
    music_wav: Path,
    srt_path: Path,
    output_mp4: Path,
    duration_s: float,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
) -> Path:
    """Render black-screen MP4 with ducked music, narration, and burned-in English subtitles."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    escaped_srt = _escape_ffmpeg_filter_path(srt_path)

    has_subtitles = srt_path.is_file() and bool(srt_path.read_text(encoding="utf-8").strip())
    video_filter = f"color=c=black:s={width}x{height}:r={fps}:d={duration_s:.3f}"
    if has_subtitles:
        video_filter += (
            f",subtitles='{escaped_srt}':"
            "force_style='FontSize=26,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            "BorderStyle=1,Outline=2,Alignment=2,MarginV=48'"
        )
    video_filter += "[vout]"

    audio_filter = (
        "[0:a]asplit=2[narr_mix][narr_sc];"
        "[1:a]aresample={sr},aformat=sample_fmts=s16:channel_layouts=mono,"
        "atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[mus];"
        "[mus][narr_sc]sidechaincompress=threshold=0.015:ratio=6:attack=40:release=350[ducked];"
        "[ducked][narr_mix]amix=inputs=2:duration=first:normalize=0,"
        "atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[aout]"
    ).format(sr=DEFAULT_SAMPLE_RATE, dur=duration_s)

    filter_complex = f"{video_filter};{audio_filter}"

    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(narration_wav),
            "-stream_loop",
            "-1",
            "-i",
            str(music_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration_s:.3f}",
            str(output_mp4),
        ]
    )
    return output_mp4


def run_radio_cut_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    narration_dir: Path | str = NARRATION_DIR,
    music_dir: Path | str = MUSIC_DIR,
    final_dir: Path | str = FINAL_DIR,
    breath_gap_s: float = BREATH_GAP_S,
    logger: RunLogger | None = None,
) -> dict[str, Any]:
    """Assemble radio_cut.mp4 from narration WAVs, ducked music, and English subtitles."""
    ensure_output_dirs()
    storyboard = validate_storyboard(storyboard_path)
    narr_dir = Path(narration_dir)
    mus_dir = Path(music_dir)
    out_final = Path(final_dir)
    out_final.mkdir(parents=True, exist_ok=True)
    run_logger = logger or RunLogger()

    t0 = time.perf_counter()
    try:
        segments, _ = build_radio_timeline(
            storyboard,
            narr_dir,
            breath_gap_s=breath_gap_s,
        )

        combined_narration = narr_dir / "radio_narration.wav"
        concatenate_narration_with_gaps(
            segments,
            combined_narration,
            breath_gap_s=breath_gap_s,
            tail_pad_s=END_TAIL_PAD_S,
        )
        total_duration_s, _, _, _ = measure_wav(combined_narration)

        music_path = find_existing_music(mus_dir)
        used_placeholder_music = False
        if music_path is None:
            music_path = generate_placeholder_drone(
                mus_dir / "placeholder_drone.wav",
                duration_s=total_duration_s,
            )
            used_placeholder_music = True

        srt_path = out_final / "radio_cut.srt"
        write_srt_subtitles(segments, srt_path)

        output_mp4 = out_final / "radio_cut.mp4"
        render_radio_cut_video(
            narration_wav=combined_narration,
            music_wav=music_path,
            srt_path=srt_path,
            output_mp4=output_mp4,
            duration_s=total_duration_s,
        )

        latency_s = time.perf_counter() - t0
        run_logger.log(
            stage="radio_cut",
            shot_id="__all__",
            model="ffmpeg",
            params={
                "breath_gap_s": breath_gap_s,
                "placeholder_music": used_placeholder_music,
                "duration_s": round(total_duration_s, 3),
            },
            latency_s=latency_s,
            cache_hit=False,
            status="ok",
        )
        return {
            "output_mp4": output_mp4,
            "narration_wav": combined_narration,
            "music_wav": music_path,
            "srt_path": srt_path,
            "duration_s": total_duration_s,
            "used_placeholder_music": used_placeholder_music,
        }
    except Exception as exc:  # noqa: BLE001
        latency_s = time.perf_counter() - t0
        run_logger.log(
            stage="radio_cut",
            shot_id="__all__",
            model="ffmpeg",
            params={"breath_gap_s": breath_gap_s},
            latency_s=latency_s,
            cache_hit=False,
            status="error",
            error=str(exc),
        )
        raise


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_radio_cut [storyboard.json]`."""
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else STORYBOARD_PATH
    summary = run_radio_cut_stage(target)
    print(
        f"Radio cut rendered: {summary['output_mp4'].as_posix()} "
        f"({summary['duration_s']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
