"""End-to-end assembly integration and run_all CLI tests."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

from PIL import Image
import pytest

from pipeline.logger import RunLogger
from pipeline.run_all import run_pipeline
from pipeline.stage_assemble import (
    END_CARD_DURATION_S,
    build_disclosure_line,
    build_mastered_audio,
    render_end_card_png,
    run_assemble_stage,
)
from pipeline.stage_music import run_music_stage
from pipeline.stage_narration import DEFAULT_SAMPLE_RATE, pcm_to_wav_bytes
from pipeline.stage_radio_cut import write_srt_subtitles
from pipeline.stage_shots import BREATH_PADDING_S, run_shots_stage


def _make_sample_pcm(duration_s: float = 0.45, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    n_frames = int(round(duration_s * sample_rate))
    buf = bytearray()
    for i in range(n_frames):
        val = 1400 if (i // 28) % 2 == 0 else -1400
        buf.extend(int(val).to_bytes(2, byteorder="little", signed=True))
    return bytes(buf)


def _probe_via_ffmpeg(mp4_path: Path) -> tuple[str, float, bool, bool]:
    """Inspect MP4 resolution, duration, and audio/video streams via `ffmpeg -i` (no ffprobe)."""
    proc = subprocess.run(
        ["ffmpeg", "-i", str(mp4_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr or ""
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    assert dur_match is not None, f"Missing Duration in ffmpeg -i:\n{stderr}"
    duration_s = (
        int(dur_match.group(1)) * 3600
        + int(dur_match.group(2)) * 60
        + float(dur_match.group(3))
    )
    res_match = re.search(r"Video:.*?,\s*(\d+x\d+)", stderr)
    assert res_match is not None, f"Missing video resolution in ffmpeg -i:\n{stderr}"
    has_video = "Video:" in stderr
    has_audio = "Audio:" in stderr
    return res_match.group(1), duration_s, has_video, has_audio


def test_end_to_end_assemble_two_shot_synthetic(tmp_path: Path) -> None:
    sb = {
        "project": {
            "title": "Heritage Assembly Integration Test",
            "language": "am",
            "target_aspect_ratios": ["16:9", "9:16"],
            "style_block": "Warm 35mm film grain.",
            "character_sheet_prompt": "Elder storyteller portrait.",
            "narrator_voice": "Charon",
            "narrator_style": "Warm storyteller.",
            "narrator_pacing": "Measured.",
            "end_card_text": "Rooted in memory.",
        },
        "music": {
            "caption": "Gentle acoustic krar drone.",
            "bpm": 72,
            "key": "D minor",
            "duration_s": 6,
            "instrumental": True,
            "candidates_seeds": [101, 202, 303],
        },
        "shots": [
            {
                "id": "shot_01",
                "reason": "Opening highland vista.",
                "duration_s": 0.8,
                "shot_type": "wide",
                "image_prompt": "Highland sunrise.",
                "motion_prompt": "Slow push in.",
                "seed": 11,
                "narration_text": "በማለዳው ጭጋግ ውስጥ።",
                "subtitle_en": "In the morning mist.",
                "image_model": "@cf/black-forest-labs/flux-2-klein-4b",
                "use_reference": False,
            },
            {
                "id": "shot_02",
                "reason": "Coffee ceremony close-up.",
                "duration_s": 0.8,
                "shot_type": "close_up",
                "image_prompt": "Clay jebena pouring coffee.",
                "motion_prompt": "Gentle steam rising.",
                "seed": 22,
                "narration_text": "አንድ ሲኒ ቡና።",
                "subtitle_en": "A single cup of coffee.",
                "image_model": "@cf/black-forest-labs/flux-2-klein-4b",
                "use_reference": True,
            },
        ],
    }
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    wan_dir = tmp_path / "outputs" / "shots_wan"
    shots_dir = tmp_path / "outputs" / "shots"
    music_dir = tmp_path / "outputs" / "music"
    final_dir = tmp_path / "outputs" / "final"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    narr_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic short WAVs (0.5s each) + timings.json + small Pillow PNGs
    timings_shots = []
    for idx, shot in enumerate(sb["shots"]):
        sid = shot["id"]
        wav_path = narr_dir / f"{sid}.wav"
        wav_path.write_bytes(pcm_to_wav_bytes(_make_sample_pcm(0.5)))
        timings_shots.append(
            {
                "shot_id": sid,
                "wav_path": wav_path.as_posix(),
                "duration_s": 0.5,
                "subtitle_en": shot["subtitle_en"],
            }
        )
        img = Image.new("RGB", (256, 256), color=(60 + idx * 80, 110, 150))
        img.save(kf_dir / f"{sid}.png", format="PNG")

    (narr_dir / "timings.json").write_text(
        json.dumps({"shots": timings_shots}),
        encoding="utf-8",
    )

    shots_res = run_shots_stage(
        sb_path,
        narration_dir=narr_dir,
        keyframes_dir=kf_dir,
        shots_wan_dir=wan_dir,
        shots_dir=shots_dir,
        logger=logger,
        validate=False,
    )
    assert len(shots_res["shots"]) == 2

    music_res = run_music_stage(
        sb_path,
        narration_dir=narr_dir,
        music_dir=music_dir,
        logger=logger,
        validate=False,
    )
    assert music_res["mode"] == "fallback_temp_track"

    asm_res = run_assemble_stage(
        sb_path,
        narration_dir=narr_dir,
        shots_dir=shots_dir,
        music_dir=music_dir,
        final_dir=final_dir,
        logger=logger,
        validate=False,
    )

    srt_path = final_dir / "subtitles.srt"
    film_16x9 = final_dir / "film_16x9.mp4"
    film_9x16 = final_dir / "film_9x16.mp4"

    assert srt_path.is_file()
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "In the morning mist." in srt_text
    assert "A single cup of coffee." in srt_text

    assert film_16x9.is_file()
    assert film_9x16.is_file()
    assert asm_res["sizes"]["film_16x9_bytes"] > 1000
    assert asm_res["sizes"]["film_9x16_bytes"] > 1000

    expected_total = 2 * (0.5 + BREATH_PADDING_S) + END_CARD_DURATION_S
    res_16, dur_16, has_v16, has_a16 = _probe_via_ffmpeg(film_16x9)
    res_9, dur_9, has_v9, has_a9 = _probe_via_ffmpeg(film_9x16)

    assert res_16 == "1920x1080"
    assert res_9 == "1080x1920"
    assert has_v16 and has_a16
    assert has_v9 and has_a9
    assert dur_16 == pytest.approx(expected_total, abs=0.35)
    assert dur_9 == pytest.approx(expected_total, abs=0.35)

    # Verify assembly stage logged to runs.jsonl
    entries = [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines()]
    asm_logs = [e for e in entries if e["stage"] == "assemble"]
    assert len(asm_logs) == 1
    assert asm_logs[0]["status"] == "ok"
    assert asm_res["disclosure"] == "Made with AI: Gemini & FLUX"
    assert asm_logs[0]["params"]["disclosure"] == "Made with AI: Gemini & FLUX"


def test_run_all_from_stage_and_radio_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb_path = tmp_path / "storyboard.json"
    from tests.fixtures import get_sample_storyboard

    sb_path.write_text(json.dumps(get_sample_storyboard(), ensure_ascii=False), encoding="utf-8")

    called: list[str] = []
    monkeypatch.setattr("pipeline.run_all.run_narration_stage", lambda _p: called.append("narration"))
    monkeypatch.setattr("pipeline.run_all.run_radio_cut_stage", lambda _p: called.append("radio_cut"))
    monkeypatch.setattr("pipeline.run_all.run_keyframes_stage", lambda _p: called.append("keyframes"))
    monkeypatch.setattr("pipeline.run_all.run_shots_stage", lambda _p: called.append("shots"))
    monkeypatch.setattr("pipeline.run_all.run_music_stage", lambda _p: called.append("music"))
    monkeypatch.setattr("pipeline.run_all.run_assemble_stage", lambda _p: called.append("assemble"))

    run_pipeline(sb_path, radio_only=True)
    assert called == ["narration", "radio_cut"]

    called.clear()
    run_pipeline(sb_path, from_stage="shots")
    assert called == ["shots", "music", "assemble"]

    called.clear()
    run_pipeline(sb_path, from_stage="narration")
    assert called == ["narration", "keyframes", "shots", "music", "assemble"]


def test_srt_line_wrapping_and_vertical_end_card_png(tmp_path: Path) -> None:
    srt_path = tmp_path / "wrapped.srt"
    write_srt_subtitles(
        [
            {
                "start_s": 0.0,
                "end_s": 3.5,
                "subtitle_en": "Across a sunlit compound, a young woman swept amid rising golden dust.",
            }
        ],
        srt_path,
    )
    srt_text = srt_path.read_text(encoding="utf-8")
    cue_lines = [ln for ln in srt_text.splitlines() if ln and "-->" not in ln and not ln.isdigit()]
    assert len(cue_lines) >= 2
    assert all(len(ln) <= 42 for ln in cue_lines)

    card_path = tmp_path / "end_card_9x16.png"
    render_end_card_png(
        card_path,
        width=1080,
        height=1920,
        title="How My Parents Met — A Family Heritage Short",
        end_card_text="A promise made in duty became the beginning of us all across generations.",
    )
    assert card_path.is_file()
    with Image.open(card_path) as img:
        assert img.size == (1080, 1920)


def test_build_disclosure_line_reflects_actual_tools(tmp_path: Path) -> None:
    shots_dir = tmp_path / "outputs" / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    music_dir = tmp_path / "outputs" / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    sb_no_flux = {
        "shots": [
            {"id": "shot_01", "image_model": "custom-model-v1"},
        ]
    }
    assert (
        build_disclosure_line(
            sb_no_flux,
            shots_dir=shots_dir,
            music_wav=music_dir / "fallback_score.wav",
        )
        == "Made with AI: Gemini"
    )

    sb_flux = {
        "shots": [
            {"id": "shot_01", "image_model": "@cf/black-forest-labs/flux-2-klein-4b"},
            {"id": "shot_02", "image_model": "@cf/black-forest-labs/flux-2-klein-9b"},
        ]
    }
    assert (
        build_disclosure_line(
            sb_flux,
            shots_dir=shots_dir,
            music_wav=music_dir / "placeholder_drone.wav",
        )
        == "Made with AI: Gemini & FLUX"
    )

    (shots_dir / "shot_01.mp4.meta.json").write_text(
        json.dumps({"extra": {"motion_source": "wan22", "motion_mode": "wan22_normalized"}}),
        encoding="utf-8",
    )
    assert (
        build_disclosure_line(
            sb_flux,
            shots_dir=shots_dir,
            music_wav=music_dir / "fallback_score.wav",
        )
        == "Made with AI: Gemini, FLUX & Wan 2.2"
    )

    assert (
        build_disclosure_line(
            sb_flux,
            shots_dir=shots_dir,
            music_wav=music_dir / "score_selected.wav",
        )
        == "Made with AI: Gemini, FLUX, Wan 2.2 & ACE-Step"
    )


def test_build_mastered_audio_normalizes_voice_loudness_before_ducking(tmp_path: Path) -> None:
    from array import array
    import math
    import wave

    def _make_toned_wav(path: Path, amp: int, dur_s: float = 0.6) -> None:
        n_frames = int(round(dur_s * DEFAULT_SAMPLE_RATE))
        arr = array("h", (amp if (i // 28) % 2 == 0 else -amp for i in range(n_frames)))
        path.write_bytes(pcm_to_wav_bytes(arr.tobytes(), sample_rate=DEFAULT_SAMPLE_RATE))

    w1 = tmp_path / "shot_01.wav"
    w2 = tmp_path / "shot_02.wav"
    music = tmp_path / "music.wav"
    out_wav = tmp_path / "master.wav"
    _make_toned_wav(w1, amp=400, dur_s=0.6)
    _make_toned_wav(w2, amp=12000, dur_s=0.6)
    _make_toned_wav(music, amp=1200, dur_s=2.0)

    timeline = [
        {"shot_id": "shot_01", "wav_path": w1, "clip_duration_s": 0.95, "narration_duration_s": 0.6},
        {"shot_id": "shot_02", "wav_path": w2, "clip_duration_s": 0.95, "narration_duration_s": 0.6},
    ]
    build_mastered_audio(
        timeline,
        music_wav=music,
        output_wav=out_wav,
        total_duration_s=1.9,
    )
    assert out_wav.is_file()

    with wave.open(str(out_wav), "rb") as wf:
        rate = wf.getframerate()
        ch = wf.getnchannels()
        arr = array("h")
        arr.frombytes(wf.readframes(wf.getnframes()))

    # Compare voiced window (first 0.5s of each 0.95s segment)
    voice_frames = int(0.5 * rate) * ch
    seg2_offset = int(0.95 * rate) * ch
    s1 = arr[:voice_frames]
    s2 = arr[seg2_offset : seg2_offset + voice_frames]
    rms1 = math.sqrt(sum(x * x for x in s1) / len(s1))
    rms2 = math.sqrt(sum(x * x for x in s2) / len(s2))
    ratio_db = abs(20.0 * math.log10(max(rms1, 1e-6) / max(rms2, 1e-6)))
    assert ratio_db < 4.0


def test_render_end_card_png_wraps_long_text_within_1080x1920_bounds(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw
    from pipeline.stage_assemble import _load_font, _wrap_text_to_width, render_end_card_png

    long_title = (
        "How My Parents Met — A Multi-Generational Ethiopian Family Heritage Chronicle Remembered Across Continents"
    )
    long_closing = (
        "From a quiet promise made in Addis Ababa during hardship to decades of shared devotion, faith, "
        "laughter, and family gathered around one table."
    )
    long_disclosure = (
        "Made with AI: Gemini 3.8 Flash Narration, Cloudflare FLUX.2 Klein 9B Keyframes, Wan 2.2 Motion & ACE-Step Score"
    )

    card_path = tmp_path / "wrapped_9x16.png"
    render_end_card_png(
        card_path,
        width=1080,
        height=1920,
        title=long_title,
        end_card_text=long_closing,
        disclosure=long_disclosure,
    )

    assert card_path.is_file()
    with Image.open(card_path) as img:
        assert img.size == (1080, 1920)
        draw = ImageDraw.Draw(img)
        max_w = 1080 * 0.84
        for text, scale in ((long_title, 0.048), (long_closing, 0.028), (long_disclosure, 0.020)):
            font = _load_font(max(14, int(1080 * scale)))
            wrapped = _wrap_text_to_width(draw, text, font, max_w)
            assert "\n" in wrapped
            for line in wrapped.splitlines():
                assert draw.textlength(line, font=font) <= max_w + 1e-6

        # Margin bands (outer 7% left/right) must remain clean background (no clipped glyph bleed)
        bg_extrema = ((14, 14), (14, 14), (18, 18))
        left_margin = img.crop((0, 0, int(1080 * 0.07), 1920))
        right_margin = img.crop((int(1080 * 0.93), 0, 1080, 1920))
        assert left_margin.getextrema() == bg_extrema
        assert right_margin.getextrema() == bg_extrema
        # Center strip must actually contain rendered non-background text pixels
        center_band = img.crop((300, 400, 780, 1520))
        assert center_band.getextrema() != bg_extrema


def test_extended_hold_shot_keeps_subtitles_and_next_shot_synced_with_audible_music(
    tmp_path: Path,
) -> None:
    from array import array
    import math
    import wave
    from pipeline.stage_assemble import _build_shot_timeline, build_mastered_audio, write_srt_subtitles
    from pipeline.stage_shots import render_ken_burns_clip

    kf_dir = tmp_path / "keyframes"
    shots_dir = tmp_path / "shots"
    narr_dir = tmp_path / "narration"
    kf_dir.mkdir(parents=True, exist_ok=True)
    shots_dir.mkdir(parents=True, exist_ok=True)
    narr_dir.mkdir(parents=True, exist_ok=True)

    for idx in (1, 2):
        Image.new("RGB", (256, 256), color=(80 * idx, 100, 130)).save(kf_dir / f"shot_0{idx}.png")
        w = narr_dir / f"shot_0{idx}.wav"
        n_frames = int(0.5 * DEFAULT_SAMPLE_RATE)
        arr = array("h", (6000 if (i // 24) % 2 == 0 else -6000 for i in range(n_frames)))
        w.write_bytes(pcm_to_wav_bytes(arr.tobytes(), sample_rate=DEFAULT_SAMPLE_RATE))

    render_ken_burns_clip(
        keyframe_path=kf_dir / "shot_01.png",
        output_path=shots_dir / "shot_01.mp4",
        target_duration_s=2.0,
        motion_mode="pan_right",
    )
    render_ken_burns_clip(
        keyframe_path=kf_dir / "shot_02.png",
        output_path=shots_dir / "shot_02.mp4",
        target_duration_s=0.85,
        motion_mode="zoom_in",
    )

    music_wav = tmp_path / "quiet_music.wav"
    m_frames = int(3.5 * DEFAULT_SAMPLE_RATE)
    m_arr = array("h", (150 if (i // 40) % 2 == 0 else -150 for i in range(m_frames)))
    music_wav.write_bytes(pcm_to_wav_bytes(m_arr.tobytes(), sample_rate=DEFAULT_SAMPLE_RATE))

    sb = {
        "shots": [
            {"id": "shot_01", "narration_text": "One.", "subtitle_en": "First line."},
            {"id": "shot_02", "narration_text": "Two.", "subtitle_en": "Second line."},
        ]
    }
    timeline, total_s = _build_shot_timeline(sb, shots_dir=shots_dir, narration_dir=narr_dir)
    assert timeline[0]["start_s"] == pytest.approx(0.0, abs=0.05)
    assert timeline[0]["end_s"] == pytest.approx(0.5, abs=0.05)
    # Continuous narration flows with 0.35s breath gap (no silent stall on extended shot_01 hold)
    assert timeline[1]["start_s"] == pytest.approx(0.85, abs=0.05)
    assert timeline[1]["end_s"] == pytest.approx(1.35, abs=0.05)
    assert total_s == pytest.approx(2.85, abs=0.1)

    srt_path = tmp_path / "sub.srt"
    write_srt_subtitles(timeline, srt_path)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:00,500" in srt_text
    assert "00:00:00,850 --> 00:00:01,350" in srt_text

    master_wav = tmp_path / "master.wav"
    build_mastered_audio(timeline, music_wav=music_wav, output_wav=master_wav, total_duration_s=total_s)
    with wave.open(str(master_wav), "rb") as wf:
        rate = wf.getframerate()
        ch = wf.getnchannels()
        out_arr = array("h")
        out_arr.frombytes(wf.readframes(wf.getnframes()))
    # shot_02 voice plays continuously at 0.85s..1.35s, and trailing outro (1.8s..2.7s) keeps music audible
    speech2_slice = out_arr[int(0.9 * rate) * ch : int(1.3 * rate) * ch]
    outro_slice = out_arr[int(1.8 * rate) * ch : int(2.7 * rate) * ch]
    speech2_rms = math.sqrt(sum(x * x for x in speech2_slice) / len(speech2_slice))
    outro_rms = math.sqrt(sum(x * x for x in outro_slice) / len(outro_slice))
    assert speech2_rms > 2500.0
    assert outro_rms > 800.0


def test_shot04_plus5s_and_shot08_4s_timeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipeline.stage_assemble import SHOT_04_EXTRA_HOLD_S, SHOT_08_DURATION_S, _build_shot_timeline

    assert SHOT_04_EXTRA_HOLD_S == 5.0
    assert SHOT_08_DURATION_S == 4.0

    shots_dir = tmp_path / "shots"
    narr_dir = tmp_path / "narration"
    shots_dir.mkdir(parents=True, exist_ok=True)
    narr_dir.mkdir(parents=True, exist_ok=True)

    sb = {"shots": []}
    for i in range(1, 9):
        sid = f"shot_{i:02d}"
        (shots_dir / f"{sid}.mp4").write_bytes(b"mp4")
        (narr_dir / f"{sid}.wav").write_bytes(b"wav")
        sb["shots"].append({"id": sid, "narration_text": sid, "subtitle_en": sid})

    monkeypatch.setattr("pipeline.stage_assemble.get_video_duration_s", lambda _p: 8.50)
    monkeypatch.setattr("pipeline.stage_assemble.measure_wav", lambda _p: (8.15, 24000, 1, 2))

    timeline, total_shots_s = _build_shot_timeline(sb, shots_dir=shots_dir, narration_dir=narr_dir)
    by_id = {item["shot_id"]: item for item in timeline}
    assert by_id["shot_04"]["clip_duration_s"] == pytest.approx(13.5, abs=0.05)
    assert by_id["shot_08"]["clip_duration_s"] == pytest.approx(4.0, abs=0.01)
    assert total_shots_s == pytest.approx(6 * 8.50 + 13.5 + 4.0, abs=0.05)
    # Continuous narration start for shot_05 remains anchored at 4 * (8.15 + 0.35) = 34.0s
    assert by_id["shot_05"]["start_s"] == pytest.approx(34.0, abs=0.05)


def test_storyboard_planned_durations_extend_short_tts_clips_above_60s(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipeline.stage_assemble import _build_shot_timeline

    shots_dir = tmp_path / "shots"
    narr_dir = tmp_path / "narration"
    shots_dir.mkdir(parents=True, exist_ok=True)
    narr_dir.mkdir(parents=True, exist_ok=True)

    sb = {"shots": []}
    for i in range(1, 9):
        sid = f"shot_{i:02d}"
        (shots_dir / f"{sid}.mp4").write_bytes(b"mp4")
        (narr_dir / f"{sid}.wav").write_bytes(b"wav")
        sb["shots"].append({"id": sid, "duration_s": 9.0, "narration_text": sid, "subtitle_en": sid})

    monkeypatch.setattr("pipeline.stage_assemble.get_video_duration_s", lambda _p: 3.5)
    monkeypatch.setattr("pipeline.stage_assemble.measure_wav", lambda _p: (3.1, 24000, 1, 2))

    timeline, total_shots_s = _build_shot_timeline(sb, shots_dir=shots_dir, narration_dir=narr_dir)
    # 7 shots at 9.0s + shot_08 at 4.0s = 67.0s (+3.0s end card = 70.0s >= 60s)
    assert total_shots_s >= 60.0
    assert timeline[1]["start_s"] == pytest.approx(9.0, abs=0.01)
    assert timeline[7]["start_s"] == pytest.approx(63.0, abs=0.01)
