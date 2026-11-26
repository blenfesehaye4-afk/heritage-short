"""Unit tests for Kaggle failure classification, fallback propagation, and partial clips."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

import app
from pipeline.config import DEFAULT_KAGGLE_KERNEL_SLUG, KAGGLE_KERNEL_SLUG
from pipeline.kaggle_runner import (
    classify_kaggle_failure,
    has_kaggle_credentials,
    resolve_kaggle_kernel_slug,
    run_wan22_on_kaggle,
)
from pipeline.logger import RunLogger
from pipeline.stage_shots import has_kaggle_credentials as stage_shots_has_kaggle_credentials, run_shots_stage
from tests.fixtures import get_sample_storyboard


def _write_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (256, 256), color=color).save(path, format="PNG")


def _write_mp4(path: Path, duration_s: float = 0.8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x180:rate=24:duration={duration_s:.3f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )


def test_classify_kaggle_failure_categories_and_key_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "KAGGLE_SECRET_KEY_XYZ_999"
    monkeypatch.setenv("KAGGLE_KEY", secret)

    code, msg = classify_kaggle_failure(f"429 Weekly GPU quota (30 hrs) exceeded for {secret}")
    assert code == "kaggle_gpu_quota_exhausted"
    assert msg == (
        "Kaggle's 30-hour weekly GPU quota is finished. "
        "Automatically falling back to local FFmpeg so your video still generates."
    )
    assert secret not in msg

    code2, msg2 = classify_kaggle_failure(f"401 Unauthorized invalid credentials {secret}")
    assert code2 == "kaggle_auth_error"
    assert "authentication failed" in msg2.lower()

    code3, msg3 = classify_kaggle_failure("Kernel timed out after 1800s")
    assert code3 == "kaggle_timeout"
    assert "timed out" in msg3.lower()

    code4, msg4 = classify_kaggle_failure(f"CUDA OOM crash with token {secret}")
    assert code4 == "kaggle_runtime_error"
    assert secret not in msg4
    assert "Automatically falling back to local FFmpeg" in msg4


def test_stage_shots_kaggle_quota_fallback_logs_and_finishes_via_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "KAGGLE_SUPER_SECRET_KEY"
    monkeypatch.setenv("KAGGLE_USERNAME", "test_user")
    monkeypatch.setenv("KAGGLE_KEY", secret)

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    wan_dir = tmp_path / "outputs" / "shots_wan"
    shots_dir = tmp_path / "outputs" / "shots"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "shot_01", "duration_s": 0.4},
                    {"shot_id": "shot_02", "duration_s": 0.4},
                    {"shot_id": "shot_03", "duration_s": 0.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    for idx, sid in enumerate(("shot_01", "shot_02", "shot_03")):
        _write_png(kf_dir / f"{sid}.png", (60 + idx * 50, 100, 140))

    # Simulate Kaggle CLI returning 30-hour weekly GPU quota error during kernel push.
    def fake_runner(cmd: list[str], **_kwargs):
        if cmd[:3] == ["kaggle", "datasets", "version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Dataset updated", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=f"429 GPU quota exceeded: 30 hours weekly limit reached ({secret})",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    callbacks: list[tuple[str, str]] = []

    def kaggle_via_fake(*args, **kwargs):
        kwargs["command_runner"] = fake_runner
        return run_wan22_on_kaggle(*args, **kwargs)

    summary = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        motion_mode="auto",
        status_callback=lambda c, m: callbacks.append((c, m)),
        kaggle_runner=kaggle_via_fake,
    )

    expected_msg = (
        "Kaggle's 30-hour weekly GPU quota is finished. "
        "Automatically falling back to local FFmpeg so your video still generates."
    )
    assert summary["kaggle_reason_code"] == "kaggle_gpu_quota_exhausted"
    assert summary["kaggle_notice"] == expected_msg
    assert summary["wan22_count"] == 0
    assert summary["ffmpeg_count"] == 3
    assert secret not in (summary["kaggle_raw_detail"] or "")
    assert any(c == "kaggle_gpu_quota_exhausted" and m == expected_msg for c, m in callbacks)

    for r in summary["shots"]:
        assert r.output_path.is_file()
        assert r.motion_source == "ffmpeg_fallback"

    log_rows = [json.loads(ln) for ln in runs_log.read_text(encoding="utf-8").splitlines()]
    assert len(log_rows) == 3
    for row in log_rows:
        assert row["params"]["motion_source"] == "ffmpeg_fallback"
        assert row["params"]["fallback_reason"] == "kaggle_gpu_quota_exhausted"
        assert row["params"]["fallback_message"] == expected_msg
    assert secret not in runs_log.read_text(encoding="utf-8")

    badge = app._format_motion_badge(
        summary["wan22_count"],
        summary["ffmpeg_count"],
        summary["kaggle_reason_code"],
    )
    assert badge == "Motion: 3/3 Local FFmpeg (Kaggle GPU quota exhausted)"


def test_stage_shots_partial_kaggle_output_uses_wan_and_ffmpeg_fallback(
    tmp_path: Path,
) -> None:
    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    wan_dir = tmp_path / "outputs" / "shots_wan"
    shots_dir = tmp_path / "outputs" / "shots"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "shot_01", "duration_s": 0.4},
                    {"shot_id": "shot_02", "duration_s": 0.4},
                    {"shot_id": "shot_03", "duration_s": 0.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    for idx, sid in enumerate(("shot_01", "shot_02", "shot_03")):
        _write_png(kf_dir / f"{sid}.png", (70 + idx * 40, 120, 160))

    # Kaggle returns only shot_01.mp4 and shot_02.mp4, leaving shot_03 missing.
    def partial_kaggle(*_args, **kwargs):
        cb = kwargs.get("status_callback")
        if cb:
            cb("kaggle_uploading", "Uploading keyframes to Kaggle...")
            cb("kaggle_running", "Running Wan 2.2 on Kaggle GPU (status: RUNNING)...")
        _write_mp4(wan_dir / "shot_01.mp4", duration_s=0.8)
        _write_mp4(wan_dir / "shot_02.mp4", duration_s=0.8)
        return {
            "ok": True,
            "reason_code": "ok",
            "user_message": "Downloaded 2 Wan 2.2 clip(s) from Kaggle.",
            "raw_detail": "",
            "clips": ["shot_01.mp4", "shot_02.mp4"],
        }

    events: list[tuple[str, str]] = []
    summary = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        motion_mode="auto",
        status_callback=lambda c, m: events.append((c, m)),
        kaggle_runner=partial_kaggle,
    )

    assert summary["wan22_count"] == 2
    assert summary["ffmpeg_count"] == 1
    assert summary["kaggle_reason_code"] == "kaggle_partial_output"
    assert "2/3" in (summary["kaggle_notice"] or "")
    assert [r.motion_source for r in summary["shots"]] == [
        "wan22",
        "wan22",
        "ffmpeg_fallback",
    ]
    assert all(r.output_path.is_file() for r in summary["shots"])

    badge = app._format_motion_badge(
        summary["wan22_count"],
        summary["ffmpeg_count"],
        summary["kaggle_reason_code"],
    )
    assert badge == "Motion: 2/3 Wan 2.2 + 1/3 FFmpeg Fallback"


def test_kaggle_auth_accepts_access_token_and_api_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "home"
    kaggle_dir = fake_home / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    assert stage_shots_has_kaggle_credentials() == (False, None)
    assert has_kaggle_credentials() == (False, None)

    # 1) KAGGLE_API_TOKEN alone succeeds without KAGGLE_USERNAME or kaggle.json
    api_tok = "KGAT_ENV_TOKEN_SECRET_111"
    monkeypatch.setenv("KAGGLE_API_TOKEN", api_tok)
    ok, sec = stage_shots_has_kaggle_credentials()
    assert ok is True
    assert sec == api_tok
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)

    # 2) ~/.kaggle/access_token alone succeeds without env vars or kaggle.json
    file_tok = "KGAT_FILE_ACCESS_TOKEN_222"
    access_file = kaggle_dir / "access_token"
    access_file.write_text(file_tok + "\n", encoding="utf-8")
    ok, sec = stage_shots_has_kaggle_credentials()
    assert ok is True
    assert sec == file_tok
    access_file.unlink()

    # 3) ~/.kaggle/kaggle.json succeeds
    json_key = "KAGGLE_JSON_SECRET_333"
    kaggle_json = kaggle_dir / "kaggle.json"
    kaggle_json.write_text(
        json.dumps({"username": "demo_user", "key": json_key}),
        encoding="utf-8",
    )
    ok, sec = stage_shots_has_kaggle_credentials()
    assert ok is True
    assert sec == json_key
    kaggle_json.unlink()

    # 4) KAGGLE_USERNAME + KAGGLE_KEY succeeds
    env_key = "KAGGLE_ENV_KEY_444"
    monkeypatch.setenv("KAGGLE_USERNAME", "env_user")
    monkeypatch.setenv("KAGGLE_KEY", env_key)
    ok, sec = stage_shots_has_kaggle_credentials()
    assert ok is True
    assert sec == env_key


def test_stage_shots_access_token_and_api_token_trigger_execution_not_false_auth_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "home"
    kaggle_dir = fake_home / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    access_secret = "KGAT_ACCESS_TOKEN_SECRET_777"
    (kaggle_dir / "access_token").write_text(access_secret, encoding="utf-8")

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    wan_dir = tmp_path / "outputs" / "shots_wan"
    shots_dir = tmp_path / "outputs" / "shots"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "shot_01", "duration_s": 0.4},
                    {"shot_id": "shot_02", "duration_s": 0.4},
                    {"shot_id": "shot_03", "duration_s": 0.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    for idx, sid in enumerate(("shot_01", "shot_02", "shot_03")):
        _write_png(kf_dir / f"{sid}.png", (40 + idx * 50, 90, 150))

    seen_cmds: list[list[str]] = []

    def quota_failing_cli(cmd: list[str], **_kwargs):
        seen_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="Dataset updated", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "push"]:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr=f"429 GPU quota exceeded using token {access_secret}",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    summary = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        motion_mode="auto",
        kaggle_runner=lambda *a, **kw: run_wan22_on_kaggle(*a, command_runner=quota_failing_cli, **kw),
    )

    assert any(c[:3] == ["kaggle", "kernels", "push"] for c in seen_cmds)
    assert summary["kaggle_reason_code"] == "kaggle_gpu_quota_exhausted"
    assert summary["ffmpeg_count"] == 3
    assert access_secret not in (summary["kaggle_raw_detail"] or "")
    assert access_secret not in (summary["kaggle_notice"] or "")
    assert access_secret not in runs_log.read_text(encoding="utf-8")

    # Also test KAGGLE_API_TOKEN without access_token file on direct run_wan22_on_kaggle
    (kaggle_dir / "access_token").unlink()
    api_secret = "KGAT_API_ENV_SECRET_888"
    monkeypatch.setenv("KAGGLE_API_TOKEN", api_secret)

    k_cmds: list[list[str]] = []

    def runtime_fail_cli(cmd: list[str], **_kwargs):
        k_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "version"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"Kernel crash {api_secret}")

    k_res = run_wan22_on_kaggle(
        sb_path,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        command_runner=runtime_fail_cli,
    )
    assert any(c[:3] == ["kaggle", "kernels", "push"] for c in k_cmds)
    assert k_res["ok"] is False
    assert k_res["reason_code"] == "kaggle_runtime_error"
    assert api_secret not in k_res["raw_detail"]
    assert api_secret not in k_res["user_message"]


def test_kaggle_kernel_slug_default_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DEFAULT_KAGGLE_KERNEL_SLUG == "bellyfy/heritage-short-wan-2-2-i2v"
    assert KAGGLE_KERNEL_SLUG == "bellyfy/heritage-short-wan-2-2-i2v"

    monkeypatch.delenv("KAGGLE_KERNEL_SLUG", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")

    assert resolve_kaggle_kernel_slug() == "bellyfy/heritage-short-wan-2-2-i2v"
    assert resolve_kaggle_kernel_slug(username="bellyfy") == "bellyfy/heritage-short-wan-2-2-i2v"
    assert resolve_kaggle_kernel_slug(username="alice") == "alice/heritage-short-wan-2-2-i2v"

    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_SLUG_TEST_TOKEN")
    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")
    kf_dir = tmp_path / "kf"
    wan_dir = tmp_path / "wan"
    _write_png(kf_dir / "shot_01.png", (50, 90, 120))

    cmds: list[list[str]] = []

    def ok_cli(cmd: list[str], **_kwargs):
        cmds.append(cmd)
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="COMPLETE", stderr="")
        if cmd[:3] == ["kaggle", "kernels", "output"]:
            out_dir = Path(cmd[cmd.index("-p") + 1])
            _write_mp4(out_dir / "shot_01.mp4", duration_s=0.6)
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    res = run_wan22_on_kaggle(
        sb_path,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        command_runner=ok_cli,
        poll_interval_s=0.0,
    )
    assert res["ok"] is True
    assert ["kaggle", "kernels", "status", "bellyfy/heritage-short-wan-2-2-i2v"] in cmds
    assert any(
        cmd[:4] == ["kaggle", "kernels", "output", "bellyfy/heritage-short-wan-2-2-i2v"]
        for cmd in cmds
    )

    monkeypatch.setenv("KAGGLE_KERNEL_SLUG", "custom-owner/custom-wan-slug")
    assert resolve_kaggle_kernel_slug(username="bellyfy") == "custom-owner/custom-wan-slug"


def test_stage_shots_retries_transient_kaggle_network_errors_and_falls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_tok = "KGAT_RETRY_SECRET_999"
    monkeypatch.setenv("KAGGLE_API_TOKEN", secret_tok)

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    wan_dir = tmp_path / "outputs" / "shots_wan"
    shots_dir = tmp_path / "outputs" / "shots"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "shot_01", "duration_s": 0.4},
                    {"shot_id": "shot_02", "duration_s": 0.4},
                    {"shot_id": "shot_03", "duration_s": 0.4},
                ]
            }
        ),
        encoding="utf-8",
    )
    for idx, sid in enumerate(("shot_01", "shot_02", "shot_03")):
        _write_png(kf_dir / f"{sid}.png", (30 + idx * 40, 80, 140))

    # Case 1: Transient ConnectionError twice, succeeds on 3rd attempt with exponential backoff
    attempts = 0
    delays: list[float] = []
    callbacks: list[tuple[str, str]] = []

    def flaky_then_ok(_sb, *, keyframes_dir, shots_wan_dir, status_callback=None):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"Temporary connection reset by peer with {secret_tok}")
        for sid in ("shot_01", "shot_02", "shot_03"):
            _write_mp4(Path(shots_wan_dir) / f"{sid}.mp4", duration_s=0.8)
        return {
            "ok": True,
            "reason_code": "ok",
            "user_message": "Downloaded 3 Wan 2.2 clip(s) from Kaggle.",
            "raw_detail": "",
            "clips": ["shot_01.mp4", "shot_02.mp4", "shot_03.mp4"],
        }

    summary_ok = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        motion_mode="auto",
        status_callback=lambda c, m: callbacks.append((c, m)),
        kaggle_runner=flaky_then_ok,
        kaggle_max_retries=2,
        kaggle_backoff_s=0.5,
        sleep_fn=delays.append,
    )
    assert attempts == 3
    assert delays == [0.5, 1.0]
    assert summary_ok["wan22_count"] == 3
    assert summary_ok["ffmpeg_count"] == 0
    assert sum(1 for c, _ in callbacks if c == "kaggle_retrying") == 2

    # Case 2: Persistent transient 503 failure exhausts retries then falls back to local FFmpeg cleanly
    for p in list(wan_dir.glob("*.mp4")) + list(shots_dir.glob("*.mp4*")):
        p.unlink()
    delays.clear()
    fail_attempts = 0

    def always_transient_fail(*_args, **_kwargs):
        nonlocal fail_attempts
        fail_attempts += 1
        return {
            "ok": False,
            "reason_code": "kaggle_runtime_error",
            "user_message": "Kaggle Wan 2.2 stopped (503 Service Unavailable). Automatically falling back to local FFmpeg.",
            "raw_detail": f"HTTP 503 Service Unavailable using {secret_tok}",
            "clips": [],
        }

    summary_fb = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        motion_mode="auto",
        kaggle_runner=always_transient_fail,
        kaggle_max_retries=2,
        kaggle_backoff_s=0.25,
        sleep_fn=delays.append,
    )
    assert fail_attempts == 3
    assert delays == [0.25, 0.5]
    assert summary_fb["wan22_count"] == 0
    assert summary_fb["ffmpeg_count"] == 3
    assert secret_tok not in (summary_fb["kaggle_raw_detail"] or "")
    assert secret_tok not in runs_log.read_text(encoding="utf-8")
