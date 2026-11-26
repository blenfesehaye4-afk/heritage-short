"""Moving Shots stage: normalize Wan 2.2 clips or render Ken Burns clips via FFmpeg."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

from pipeline.cache import StageCache
from pipeline.config import (
    KEYFRAMES_DIR,
    NARRATION_DIR,
    SHOTS_DIR,
    SHOTS_WAN_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
)
from pipeline.kaggle_runner import (
    classify_kaggle_failure,
    has_kaggle_credentials,
    redact_kaggle_secrets,
    run_wan22_on_kaggle,
)
from pipeline.logger import RunLogger
from pipeline.validate import validate_storyboard

TARGET_FPS = 24
OUTPUT_WIDTH = 1024
OUTPUT_HEIGHT = 1024
BREATH_PADDING_S = 0.35
WAN_EDGE_TRIM_S = 0.25

MOTION_DIRECTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_TRANSIENT_KAGGLE_ERROR_RE = re.compile(
    r"(connection|network|socket|dns|name resolution|temporarily unavailable|"
    r"remote end closed|remotedisconnected|reset by peer|broken pipe|eof occurred|"
    r"ssl|tls|handshake|unreachable|timed out|timeout|502|503|504|"
    r"bad gateway|service unavailable|gateway timeout)",
    re.IGNORECASE,
)


def is_transient_kaggle_error(
    reason_code: str | None = None,
    detail_text: str | None = None,
    exc: BaseException | None = None,
) -> bool:
    """Return True only for transient network/connectivity errors worth a brief retry."""
    if reason_code in {"kaggle_gpu_quota_exhausted", "kaggle_auth_error"}:
        return False
    lower = (detail_text or "").lower()
    if reason_code == "kaggle_timeout" and "timed out after" in lower:
        return False
    if exc is not None and isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        if not isinstance(exc, FileNotFoundError):
            return True
    return bool(_TRANSIENT_KAGGLE_ERROR_RE.search(detail_text or ""))


def _run_kaggle_with_retries(
    runner: Callable[..., dict[str, Any]],
    storyboard_path: Path | str,
    *,
    keyframes_dir: Path,
    shots_wan_dir: Path,
    status_callback: Callable[[str, str], None] | None = None,
    max_retries: int = 2,
    backoff_s: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    auth_secret: str | None = None,
) -> dict[str, Any]:
    """Call the Kaggle runner with brief exponential backoff on transient network errors."""
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        try:
            k_res = runner(
                storyboard_path,
                keyframes_dir=keyframes_dir,
                shots_wan_dir=shots_wan_dir,
                status_callback=status_callback,
            )
            if k_res.get("ok", False):
                return k_res

            reason_code = str(k_res.get("reason_code") or "kaggle_runtime_error")
            combined_detail = f"{k_res.get('user_message') or ''} {k_res.get('raw_detail') or ''}".strip()
            transient = is_transient_kaggle_error(reason_code, combined_detail)
            if not transient or attempt >= attempts - 1:
                return k_res
        except Exception as exc:  # noqa: BLE001
            redacted = redact_kaggle_secrets(str(exc), kaggle_key=auth_secret)
            code, msg = classify_kaggle_failure(redacted, kaggle_key=auth_secret)
            transient = is_transient_kaggle_error(code, redacted, exc=exc)
            if not transient or attempt >= attempts - 1:
                return {
                    "ok": False,
                    "reason_code": code,
                    "user_message": msg,
                    "raw_detail": redacted,
                    "clips": [],
                }

        delay = max(0.0, float(backoff_s)) * (2**attempt)
        retry_msg = (
            f"Transient Kaggle network error (attempt {attempt + 1}/{attempts}); "
            f"retrying in {delay:.1f}s..."
        )
        print(f"[shots] {retry_msg}")
        if status_callback is not None:
            status_callback("kaggle_retrying", retry_msg)
        if delay > 0:
            sleep_fn(delay)

    return {
        "ok": False,
        "reason_code": "kaggle_runtime_error",
        "user_message": "Kaggle Wan 2.2 could not be reached. Automatically falling back to local FFmpeg.",
        "raw_detail": "",
        "clips": [],
    }


@dataclass(frozen=True)
class ShotVideoResult:
    """Result for a single processed shot clip."""

    shot_id: str
    output_path: Path
    source_path: Path
    motion_mode: str
    target_duration_s: float
    cache_hit: bool
    latency_s: float
    motion_source: str = "ffmpeg_fallback"


def _sha256_file_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.strip()}"
        )
    return proc


def get_video_duration_s(video_path: Path | str) -> float:
    """Measure video duration using `ffmpeg -i` stderr parsing (never ffprobe)."""
    proc = subprocess.run(
        ["ffmpeg", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _DURATION_RE.search(proc.stderr or "")
    if not match:
        raise RuntimeError(
            f"Could not parse Duration from `ffmpeg -i {video_path}`:\n{proc.stderr}"
        )
    hours, minutes, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
    return hours * 3600.0 + minutes * 60.0 + secs


def load_shot_target_durations(
    storyboard: dict[str, Any],
    narration_dir: Path,
    *,
    breath_padding_s: float = BREATH_PADDING_S,
) -> dict[str, float]:
    """Return target clip duration per shot from timings.json (+0.35s) or shot.duration_s."""
    timings_path = narration_dir / "timings.json"
    timings_map: dict[str, float] = {}
    if timings_path.is_file():
        data = json.loads(timings_path.read_text(encoding="utf-8"))
        for entry in data.get("shots", []):
            sid = entry.get("shot_id")
            dur = entry.get("duration_s")
            if sid and dur is not None and float(dur) > 0:
                timings_map[str(sid)] = float(dur)

    targets: dict[str, float] = {}
    for shot in storyboard["shots"]:
        shot_id = shot["id"]
        if shot_id in timings_map:
            targets[shot_id] = round(timings_map[shot_id] + breath_padding_s, 4)
        else:
            targets[shot_id] = round(float(shot["duration_s"]), 4)
    return targets


def normalize_wan_clip(
    *,
    wan_path: Path,
    output_path: Path,
    target_duration_s: float,
    fps: int = TARGET_FPS,
) -> Path:
    """Normalize a Wan 2.2 MP4 to 24 fps yuv420p, trimming weak edges and padding/trimming to target."""
    raw_dur = get_video_duration_s(wan_path)

    # Trim weak first/last 0.25s only when the raw clip has enough excess duration.
    if raw_dur >= target_duration_s + 2 * WAN_EDGE_TRIM_S:
        start_trim = WAN_EDGE_TRIM_S
        available_dur = raw_dur - 2 * WAN_EDGE_TRIM_S
    elif raw_dur >= target_duration_s + WAN_EDGE_TRIM_S:
        start_trim = WAN_EDGE_TRIM_S
        available_dur = raw_dur - WAN_EDGE_TRIM_S
    else:
        start_trim = 0.0
        available_dur = raw_dur

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf_parts = [
        f"fps={fps}",
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:force_original_aspect_ratio=decrease",
        f"pad={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black",
        "format=yuv420p",
    ]
    if available_dur < target_duration_s - 0.01:
        pad_s = target_duration_s - available_dur + 0.05
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_s:.3f}")
    vf_parts.append(f"trim=duration={target_duration_s:.3f},setpts=PTS-STARTPTS")

    cmd: list[str] = ["ffmpeg", "-y"]
    if start_trim > 0:
        cmd.extend(["-ss", f"{start_trim:.3f}"])
    cmd.extend(
        [
            "-i",
            str(wan_path),
            "-vf",
            ",".join(vf_parts),
            "-r",
            str(fps),
            "-t",
            f"{target_duration_s:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output_path),
        ]
    )
    _run_ffmpeg(cmd)
    return output_path


def _zoompan_filter(motion_mode: str, total_frames: int, fps: int = TARGET_FPS) -> str:
    denom = max(1, total_frames - 1)
    if motion_mode == "zoom_in":
        expr = f"z='1+0.12*min(on/{denom},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == "zoom_out":
        expr = f"z='1.12-0.12*min(on/{denom},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == "pan_left":
        expr = f"z='1.10':x='(iw-iw/zoom)*(1-min(on/{denom},1))':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == "pan_right":
        expr = f"z='1.10':x='(iw-iw/zoom)*min(on/{denom},1)':y='ih/2-(ih/zoom/2)'"
    else:
        raise ValueError(f"Unsupported Ken Burns motion_mode: {motion_mode}")

    return (
        "scale=2048:2048:flags=lanczos,"
        f"zoompan={expr}:d={total_frames}:s={OUTPUT_WIDTH}x{OUTPUT_HEIGHT}:fps={fps},"
        "format=yuv420p"
    )


def render_ken_burns_clip(
    *,
    keyframe_path: Path,
    output_path: Path,
    target_duration_s: float,
    motion_mode: str,
    fps: int = TARGET_FPS,
) -> Path:
    """Render a smooth 24 fps Ken Burns clip from a keyframe PNG via FFmpeg."""
    total_frames = max(1, int(round(target_duration_s * fps)))
    exact_dur = total_frames / float(fps)
    vf = _zoompan_filter(motion_mode, total_frames, fps=fps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(keyframe_path),
            "-vf",
            vf,
            "-r",
            str(fps),
            "-t",
            f"{exact_dur:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output_path),
        ]
    )
    return output_path


def run_shots_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    narration_dir: Path | str = NARRATION_DIR,
    keyframes_dir: Path | str = KEYFRAMES_DIR,
    shots_wan_dir: Path | str = SHOTS_WAN_DIR,
    shots_dir: Path | str = SHOTS_DIR,
    cache: StageCache | None = None,
    logger: RunLogger | None = None,
    validate: bool = True,
    motion_mode: str = "auto",
    status_callback: Callable[[str, str], None] | None = None,
    kaggle_runner: Callable[..., dict[str, Any]] | None = None,
    kaggle_max_retries: int = 2,
    kaggle_backoff_s: float = 1.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Build normalized 24 fps shot MP4s from Wan 2.2 outputs or Ken Burns fallback."""
    ensure_output_dirs()
    storyboard = (
        validate_storyboard(storyboard_path)
        if validate
        else json.loads(Path(storyboard_path).read_text(encoding="utf-8"))
    )
    narr_dir = Path(narration_dir)
    kf_dir = Path(keyframes_dir)
    wan_dir = Path(shots_wan_dir)
    out_dir = Path(shots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_cache = cache or StageCache()
    run_logger = logger or RunLogger()

    targets = load_shot_target_durations(storyboard, narr_dir)
    shots_list = storyboard["shots"]

    kaggle_notice: str | None = None
    kaggle_reason_code: str | None = None
    kaggle_raw_detail: str | None = None

    if motion_mode == "auto":
        needs_wan_attempt = False
        for idx, shot in enumerate(shots_list):
            sid = shot["id"]
            if (wan_dir / f"{sid}.mp4").is_file():
                continue
            kf_p = kf_dir / f"{sid}.png"
            out_p = out_dir / f"{sid}.mp4"
            if not kf_p.is_file() or not out_p.is_file():
                needs_wan_attempt = True
                break
            kb_mode = f"ken_burns_{MOTION_DIRECTIONS[idx % len(MOTION_DIRECTIONS)]}"
            hit, _, _ = stage_cache.check(
                stage="shots",
                shot_id=sid,
                output_path=out_p,
                inputs={
                    "input_media_sha256": _sha256_file_hex(kf_p),
                    "target_duration_s": targets[sid],
                    "motion_mode": kb_mode,
                },
                file_deps=[kf_p],
            )
            if not hit:
                needs_wan_attempt = True
                break

        if needs_wan_attempt:
            has_auth, auth_secret = has_kaggle_credentials()
            if kaggle_runner is None and not has_auth:
                kaggle_reason_code = "kaggle_auth_error"
                kaggle_notice = "Kaggle API authentication failed. Automatically falling back to local FFmpeg."
                kaggle_raw_detail = (
                    "Missing Kaggle API credentials "
                    "(KAGGLE_API_TOKEN, ~/.kaggle/access_token, KAGGLE_USERNAME / KAGGLE_KEY, or ~/.kaggle/kaggle.json)."
                )
                print(f"[shots] {kaggle_notice}")
                if status_callback is not None:
                    status_callback(kaggle_reason_code, kaggle_notice)
            else:
                runner = kaggle_runner or run_wan22_on_kaggle
                k_res = _run_kaggle_with_retries(
                    runner,
                    storyboard_path,
                    keyframes_dir=kf_dir,
                    shots_wan_dir=wan_dir,
                    status_callback=status_callback,
                    max_retries=kaggle_max_retries,
                    backoff_s=kaggle_backoff_s,
                    sleep_fn=sleep_fn,
                    auth_secret=auth_secret,
                )
                if not k_res.get("ok", False):
                    kaggle_reason_code = str(k_res.get("reason_code") or "kaggle_runtime_error")
                    kaggle_notice = str(
                        k_res.get("user_message")
                        or "Kaggle Wan 2.2 did not complete. Automatically falling back to local FFmpeg."
                    )
                    kaggle_raw_detail = redact_kaggle_secrets(
                        str(k_res.get("raw_detail") or ""),
                        kaggle_key=auth_secret,
                    )
                    print(f"[shots] {kaggle_notice}")
                    if status_callback is not None:
                        status_callback(kaggle_reason_code, kaggle_notice)
                else:
                    missing_ids = [
                        s["id"] for s in shots_list if not (wan_dir / f"{s['id']}.mp4").is_file()
                    ]
                    if missing_ids:
                        wan_done = len(shots_list) - len(missing_ids)
                        kaggle_reason_code = "kaggle_partial_output"
                        kaggle_notice = (
                            f"Kaggle Wan 2.2 completed {wan_done}/{len(shots_list)} shot(s); "
                            f"automatically falling back to local FFmpeg for the remaining {len(missing_ids)} shot(s)."
                        )
                        kaggle_raw_detail = f"Missing Wan 2.2 clips: {', '.join(missing_ids)}"
                        print(f"[shots] {kaggle_notice}")
                        if status_callback is not None:
                            status_callback(kaggle_reason_code, kaggle_notice)

    results: list[ShotVideoResult] = []

    for idx, shot in enumerate(shots_list):
        shot_id = shot["id"]
        target_dur = targets[shot_id]
        output_path = out_dir / f"{shot_id}.mp4"
        wan_path = wan_dir / f"{shot_id}.mp4"
        kf_path = kf_dir / f"{shot_id}.png"

        if motion_mode != "ffmpeg_only" and wan_path.is_file():
            source_path = wan_path
            shot_motion_mode = "wan22_normalized"
            model_name = "wan2.2-ti2v-5b-ffmpeg-norm"
            motion_source = "wan22"
        else:
            source_path = kf_path
            shot_motion_mode = f"ken_burns_{MOTION_DIRECTIONS[idx % len(MOTION_DIRECTIONS)]}"
            model_name = "ffmpeg-zoompan"
            motion_source = "ffmpeg_local" if motion_mode == "ffmpeg_only" else "ffmpeg_fallback"

        log_params: dict[str, Any] = {
            "motion_mode": shot_motion_mode,
            "target_duration_s": target_dur,
            "motion_source": motion_source,
        }
        if motion_source == "ffmpeg_fallback" and kaggle_reason_code:
            log_params["fallback_reason"] = kaggle_reason_code
            log_params["fallback_message"] = kaggle_notice

        t0 = time.perf_counter()
        try:
            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Missing input media for shot '{shot_id}': neither {wan_path} nor {kf_path} exists."
                )

            input_sha = _sha256_file_hex(source_path)
            cache_inputs = {
                "input_media_sha256": input_sha,
                "target_duration_s": target_dur,
                "motion_mode": shot_motion_mode,
            }
            hit, input_hash, _ = stage_cache.check(
                stage="shots",
                shot_id=shot_id,
                output_path=output_path,
                inputs=cache_inputs,
                file_deps=[source_path],
            )

            if hit:
                latency_s = time.perf_counter() - t0
                run_logger.log(
                    stage="shots",
                    shot_id=shot_id,
                    model=model_name,
                    params=log_params,
                    seed=int(shot["seed"]),
                    latency_s=latency_s,
                    cache_hit=True,
                    status="ok",
                )
                results.append(
                    ShotVideoResult(
                        shot_id=shot_id,
                        output_path=output_path,
                        source_path=source_path,
                        motion_mode=shot_motion_mode,
                        target_duration_s=target_dur,
                        cache_hit=True,
                        latency_s=latency_s,
                        motion_source=motion_source,
                    )
                )
                continue

            if motion_source == "wan22":
                normalize_wan_clip(
                    wan_path=wan_path,
                    output_path=output_path,
                    target_duration_s=target_dur,
                )
            else:
                kb_dir = MOTION_DIRECTIONS[idx % len(MOTION_DIRECTIONS)]
                render_ken_burns_clip(
                    keyframe_path=kf_path,
                    output_path=output_path,
                    target_duration_s=target_dur,
                    motion_mode=kb_dir,
                )

            stage_cache.write_meta(
                stage="shots",
                shot_id=shot_id,
                output_path=output_path,
                input_hash=input_hash,
                extra={
                    "motion_mode": shot_motion_mode,
                    "motion_source": motion_source,
                    "source_path": source_path.as_posix(),
                    "target_duration_s": target_dur,
                },
            )
            latency_s = time.perf_counter() - t0
            run_logger.log(
                stage="shots",
                shot_id=shot_id,
                model=model_name,
                params=log_params,
                seed=int(shot["seed"]),
                latency_s=latency_s,
                cache_hit=False,
                status="ok",
            )
            results.append(
                ShotVideoResult(
                    shot_id=shot_id,
                    output_path=output_path,
                    source_path=source_path,
                    motion_mode=shot_motion_mode,
                    target_duration_s=target_dur,
                    cache_hit=False,
                    latency_s=latency_s,
                    motion_source=motion_source,
                )
            )
        except Exception as exc:  # noqa: BLE001
            latency_s = time.perf_counter() - t0
            run_logger.log(
                stage="shots",
                shot_id=shot_id,
                model=model_name,
                params=log_params,
                seed=int(shot["seed"]),
                latency_s=latency_s,
                cache_hit=False,
                status="error",
                error=redact_kaggle_secrets(str(exc)),
            )
            raise

    wan22_count = sum(1 for r in results if r.motion_source == "wan22")
    ffmpeg_count = len(results) - wan22_count
    return {
        "shots": results,
        "total_duration_s": round(sum(r.target_duration_s for r in results), 4),
        "kaggle_notice": kaggle_notice,
        "kaggle_reason_code": kaggle_reason_code,
        "kaggle_raw_detail": kaggle_raw_detail,
        "wan22_count": wan22_count,
        "ffmpeg_count": ffmpeg_count,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_shots [storyboard.json]`."""
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else STORYBOARD_PATH
    summary = run_shots_stage(target)
    hits = sum(1 for r in summary["shots"] if r.cache_hit)
    print(
        f"Shots complete: {len(summary['shots'])} clips ({hits} cache hits), "
        f"{summary['total_duration_s']:.2f}s total"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
