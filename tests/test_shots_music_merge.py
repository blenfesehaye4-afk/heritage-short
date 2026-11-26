"""Tests for stage_shots, stage_music, merge_logs, and Kaggle runner scripts."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from pipeline.config import ROOT_DIR
from pipeline.logger import RunLogger
from pipeline.merge_logs import merge_kaggle_logs
from pipeline.stage_music import (
    TAIL_EXTRA_S,
    find_selected_score,
    run_music_stage,
    select_music_candidate,
)
from pipeline.stage_narration import DEFAULT_SAMPLE_RATE, measure_wav, pcm_to_wav_bytes
from pipeline.stage_radio_cut import find_existing_music
from pipeline.stage_shots import (
    BREATH_PADDING_S,
    get_video_duration_s,
    run_shots_stage,
)
from tests.fixtures import get_sample_storyboard


def _write_test_png(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (256, 256), color=color)
    img.save(path, format="PNG")


def _write_test_mp4(path: Path, duration_s: float, fps: int = 30) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x180:rate={fps}:duration={duration_s:.3f}",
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


def test_stage_shots_ken_burns_wan_override_and_caching(tmp_path: Path) -> None:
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
    timings = {
        "shots": [
            {"shot_id": "shot_01", "duration_s": 0.65},
            {"shot_id": "shot_02", "duration_s": 0.85},
            {"shot_id": "shot_03", "duration_s": 0.55},
        ]
    }
    (narr_dir / "timings.json").write_text(json.dumps(timings), encoding="utf-8")

    _write_test_png(kf_dir / "shot_01.png", (180, 70, 50))
    _write_test_png(kf_dir / "shot_02.png", (50, 140, 80))
    _write_test_png(kf_dir / "shot_03.png", (60, 90, 180))

    # First run: all 3 shots render Ken Burns clips cycling motion directions
    res1 = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
    )
    assert [r.motion_mode for r in res1["shots"]] == [
        "ken_burns_zoom_in",
        "ken_burns_zoom_out",
        "ken_burns_pan_left",
    ]
    assert [r.cache_hit for r in res1["shots"]] == [False, False, False]

    expected_durs = [0.65 + BREATH_PADDING_S, 0.85 + BREATH_PADDING_S, 0.55 + BREATH_PADDING_S]
    for shot_res, exp in zip(res1["shots"], expected_durs):
        assert shot_res.output_path.is_file()
        actual = get_video_duration_s(shot_res.output_path)
        assert actual == pytest.approx(exp, abs=0.15)

    # Second run unchanged: all 3 hit cache
    res2 = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
    )
    assert [r.cache_hit for r in res2["shots"]] == [True, True, True]

    # Add Wan 2.2 MP4 for shot_02 (longer -> trimmed) and shot_03 (shorter -> padded)
    _write_test_mp4(wan_dir / "shot_02.mp4", duration_s=2.0, fps=30)
    _write_test_mp4(wan_dir / "shot_03.mp4", duration_s=0.4, fps=30)

    res3 = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
    )
    assert [r.cache_hit for r in res3["shots"]] == [True, False, False]
    assert [r.motion_mode for r in res3["shots"]] == [
        "ken_burns_zoom_in",
        "wan22_normalized",
        "wan22_normalized",
    ]
    assert get_video_duration_s(shots_dir / "shot_02.mp4") == pytest.approx(1.20, abs=0.15)
    assert get_video_duration_s(shots_dir / "shot_03.mp4") == pytest.approx(0.90, abs=0.15)


def test_stage_music_fallback_and_selected_acestep(tmp_path: Path) -> None:
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(get_sample_storyboard(), ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    music_dir = tmp_path / "outputs" / "music"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps(
            {
                "shots": [
                    {"shot_id": "shot_01", "duration_s": 1.0},
                    {"shot_id": "shot_02", "duration_s": 1.0},
                    {"shot_id": "shot_03", "duration_s": 1.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Fallback mode: total film (3 * (1.0 + 0.35) = 4.05) + 4.0 = 8.05s
    m1 = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=logger,
    )
    assert m1["mode"] == "fallback_temp_track"
    assert m1["cache_hit"] is False
    assert m1["score_path"].name == "fallback_score.wav"
    dur, _, _, _ = measure_wav(m1["score_path"])
    assert dur == pytest.approx(4.05 + TAIL_EXTRA_S, abs=0.1)

    # Re-run hits cache
    m2 = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=logger,
    )
    assert m2["mode"] == "fallback_temp_track"
    assert m2["cache_hit"] is True

    # Place selected ACE-Step WAV -> switches to selected_acestep
    selected_wav = music_dir / "score_selected.wav"
    pcm = b"\x00\x00" * int(DEFAULT_SAMPLE_RATE * 2.5)
    selected_wav.write_bytes(pcm_to_wav_bytes(pcm, sample_rate=DEFAULT_SAMPLE_RATE))

    m3 = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=logger,
    )
    assert m3["mode"] == "selected_acestep"
    assert m3["score_path"] == selected_wav
    assert m3["cache_hit"] is False
    assert m3["duration_s"] == pytest.approx(2.5, abs=1e-3)

    # Re-run hits cache in selected_acestep mode
    m4 = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=logger,
    )
    assert m4["mode"] == "selected_acestep"
    assert m4["cache_hit"] is True


def test_stage_music_ignores_unselected_kaggle_candidates(tmp_path: Path) -> None:
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(get_sample_storyboard(), ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    music_dir = tmp_path / "outputs" / "music"
    narr_dir.mkdir(parents=True, exist_ok=True)
    music_dir.mkdir(parents=True, exist_ok=True)

    pcm = b"\x00\x00" * int(DEFAULT_SAMPLE_RATE * 1.0)
    for idx in (1, 2, 3):
        (music_dir / f"score_cand_{idx}.wav").write_bytes(
            pcm_to_wav_bytes(pcm, sample_rate=DEFAULT_SAMPLE_RATE)
        )

    res = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
    )
    assert res["mode"] == "fallback_temp_track"
    assert res["score_path"].name == "fallback_score.wav"


def test_select_music_candidate_records_reason_and_updates_score(tmp_path: Path) -> None:
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(get_sample_storyboard(), ensure_ascii=False), encoding="utf-8")

    music_dir = tmp_path / "outputs" / "music"
    music_dir.mkdir(parents=True, exist_ok=True)
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    pcm = b"\x00\x00" * int(DEFAULT_SAMPLE_RATE * 1.5)
    for idx in (1, 2, 3):
        (music_dir / f"score_cand_{idx}.wav").write_bytes(
            pcm_to_wav_bytes(pcm, sample_rate=DEFAULT_SAMPLE_RATE)
        )

    meta = select_music_candidate(
        2,
        reason="Warmest krar phrasing and cleanest breath under narration.",
        music_dir=music_dir,
        storyboard_path=sb_path,
        logger=logger,
    )
    assert meta["selected_candidate"] == 2
    assert meta["seed"] == 202
    assert (music_dir / "score_selected.wav").is_file()
    selection_json = json.loads((music_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection_json["reason"] == "Warmest krar phrasing and cleanest breath under narration."


def test_merge_logs_deduplicates_across_runs(tmp_path: Path) -> None:
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    logger.log(
        stage="keyframes",
        shot_id="shot_01",
        model="@cf/black-forest-labs/flux-2-klein-4b",
        seed=4101,
        latency_s=1.2,
        status="ok",
        timestamp="2026-11-25T12:00:00+00:00",
    )

    wan_log = tmp_path / "kaggle_runs.jsonl"
    wan_entries = [
        {
            "timestamp": "2026-11-25T13:00:00+00:00",
            "stage": "shots_wan",
            "shot_id": "shot_01",
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "params": {"width": 832, "height": 480},
            "seed": 4101,
            "latency_s": 42.5,
            "gpu_minutes": 0.708333,
            "status": "ok",
        },
        {
            "timestamp": "2026-11-25T13:01:00+00:00",
            "stage": "shots_wan",
            "shot_id": "shot_02",
            "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "params": {"width": 832, "height": 480},
            "seed": 4102,
            "latency_s": 41.0,
            "gpu_minutes": 0.683333,
            "status": "ok",
        },
    ]
    wan_log.write_text(
        "\n".join(json.dumps(e) for e in wan_entries) + "\n",
        encoding="utf-8",
    )

    music_log = tmp_path / "kaggle_music_runs.jsonl"
    music_log.write_text(
        json.dumps(
            {
                "timestamp": "2026-11-25T14:00:00+00:00",
                "stage": "music_kaggle",
                "shot_id": "score_cand_1",
                "model": "ACE-Step/Ace-Step1.5",
                "seed": 101,
                "latency_s": 18.0,
                "gpu_minutes": 0.3,
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    first = merge_kaggle_logs([wan_log, music_log], runs_log_path=runs_log)
    assert first == {"imported": 3, "skipped": 0, "total_in_runs_jsonl": 4}

    # Re-running merge must skip all 3 already-imported records
    second = merge_kaggle_logs([wan_log, music_log], runs_log_path=runs_log)
    assert second == {"imported": 0, "skipped": 3, "total_in_runs_jsonl": 4}
    assert len(runs_log.read_text(encoding="utf-8").splitlines()) == 4


def test_kaggle_scripts_valid_python_syntax() -> None:
    for script in (
        ROOT_DIR / "notebooks" / "kaggle_wan22_i2v.py",
        ROOT_DIR / "notebooks" / "kaggle_acestep_music.py",
    ):
        assert script.is_file()
        source = script.read_text(encoding="utf-8")
        ast.parse(source, filename=str(script))


def test_unselected_score_candidates_ignored_until_selected(tmp_path: Path) -> None:
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(get_sample_storyboard(), ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    music_dir = tmp_path / "outputs" / "music"
    narr_dir.mkdir(parents=True, exist_ok=True)
    music_dir.mkdir(parents=True, exist_ok=True)
    (narr_dir / "timings.json").write_text(
        json.dumps({"shots": [{"shot_id": "shot_01", "duration_s": 1.0}]}),
        encoding="utf-8",
    )

    pcm = b"\x00\x00" * int(DEFAULT_SAMPLE_RATE * 1.2)
    wav_bytes = pcm_to_wav_bytes(pcm, sample_rate=DEFAULT_SAMPLE_RATE)
    for idx in (1, 2, 3):
        (music_dir / f"score_cand_{idx}.wav").write_bytes(wav_bytes)
    (music_dir / "placeholder_drone.wav").write_bytes(wav_bytes)

    assert find_selected_score(music_dir) is None
    assert find_existing_music(music_dir) is None

    res_before = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
    )
    assert res_before["mode"] == "fallback_temp_track"
    assert res_before["score_path"].name == "fallback_score.wav"
    assert find_selected_score(music_dir) is None
    assert find_existing_music(music_dir).name == "fallback_score.wav"

    select_music_candidate(
        2,
        reason="Candidate 2 best fits the warm nostalgic pacing.",
        music_dir=music_dir,
        storyboard_path=sb_path,
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
    )
    assert find_selected_score(music_dir) == music_dir / "score_selected.wav"
    assert find_existing_music(music_dir) == music_dir / "score_selected.wav"

    res_after = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
    )
    assert res_after["mode"] == "selected_acestep"
    assert res_after["score_path"] == music_dir / "score_selected.wav"