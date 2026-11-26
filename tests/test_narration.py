"""Unit and integration tests for narration, radio cut, and smoke test stages."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
import wave

import pytest

from pipeline.key_pool import ApiKeyPool
from pipeline.logger import RunLogger
from tests.fixtures import get_sample_storyboard
from pipeline.smoke_test import SMOKE_TEXT_MODEL, run_smoke_test
from pipeline.stage_narration import (
    AMHARIC_LOCK_INSTRUCTION,
    AMHARIC_TONE_DIRECTION,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_TTS_SEED,
    DEFAULT_TTS_TEMPERATURE,
    FALLBACK_TTS_MODEL,
    PRIMARY_TTS_MODEL,
    build_language_lock_instruction,
    ensure_wav_bytes,
    measure_wav,
    pcm_to_wav_bytes,
    run_narration_stage,
)
from pipeline.stage_radio_cut import (
    BREATH_GAP_S,
    END_TAIL_PAD_S,
    run_radio_cut_stage,
)


def _make_pcm_bytes(duration_s: float = 0.4, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Create valid 16-bit mono PCM bytes of exact duration."""
    n_frames = int(round(duration_s * sample_rate))
    # Small deterministic square/triangle wave so audio isn't purely zero bytes.
    samples = bytearray()
    for i in range(n_frames):
        val = 1200 if (i // 30) % 2 == 0 else -1200
        samples.extend(int(val).to_bytes(2, byteorder="little", signed=True))
    return bytes(samples)


def _make_tts_response(audio_bytes: bytes, mime_type: str | None = "audio/L16;codec=pcm;rate=24000") -> SimpleNamespace:
    inline = SimpleNamespace(data=audio_bytes, mime_type=mime_type)
    part = SimpleNamespace(inline_data=inline)
    content = SimpleNamespace(parts=[part])
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate])


def test_pcm_to_wav_wrapping_and_already_wav_passthrough() -> None:
    pcm = _make_pcm_bytes(duration_s=0.5, sample_rate=24000)
    wrapped = ensure_wav_bytes(pcm, mime_type="audio/L16;codec=pcm;rate=24000")
    assert wrapped[:4] == b"RIFF"
    assert wrapped[8:12] == b"WAVE"

    with wave.open(io.BytesIO(wrapped), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 12000

    # Already-WAV input should not be double-wrapped
    already_wav = pcm_to_wav_bytes(pcm, sample_rate=24000)
    preserved = ensure_wav_bytes(already_wav, mime_type="audio/wav")
    assert preserved == already_wav


def test_narration_verbatim_request_timings_and_cache_hits(tmp_path: Path) -> None:
    storyboard_src = get_sample_storyboard()
    storyboard_file = tmp_path / "storyboard.json"
    storyboard_file.write_text(json.dumps(storyboard_src, ensure_ascii=False), encoding="utf-8")

    narration_dir = tmp_path / "outputs" / "narration"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    pool = ApiKeyPool(keys=["TEST_GEMINI_KEY_1", "TEST_GEMINI_KEY_2"], sleep_fn=lambda _: None)

    recorded_calls: list[dict] = []
    pcm_payload = _make_pcm_bytes(duration_s=0.5, sample_rate=24000)

    class MockModels:
        def generate_content(self, *, model: str, contents, config):
            recorded_calls.append({"model": model, "contents": contents, "config": config})
            return _make_tts_response(pcm_payload)

    def client_factory(_api_key: str):
        return SimpleNamespace(models=MockModels())

    # First run: 3 misses
    manifest_1 = run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=client_factory,
    )
    assert len(recorded_calls) == 3
    assert len(manifest_1["shots"]) == 3
    assert all(s["cache_hit"] is False for s in manifest_1["shots"])
    assert manifest_1["total_narration_s"] == pytest.approx(1.5, abs=1e-3)
    assert (narration_dir / "timings.json").is_file()

    # Verify verbatim text and speech_metadata/speech_config on every API call
    project = storyboard_src["project"]
    for idx, call in enumerate(recorded_calls):
        assert call["model"] == PRIMARY_TTS_MODEL
        part = call["contents"][0].parts[0]
        assert part.text == storyboard_src["shots"][idx]["narration_text"]
        assert project["narrator_style"] not in part.text
        assert project["narrator_pacing"] not in part.text
        assert project["narrator_style"] in part.speech_metadata.style
        assert project["narrator_pacing"] in part.speech_metadata.style
        assert call["config"].response_modalities == ["AUDIO"]
        assert (
            call["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
            == project["narrator_voice"]
        )

    # Verify WAV duration measured via wave module
    for shot in storyboard_src["shots"]:
        dur, rate, ch, width = measure_wav(narration_dir / f"{shot['id']}.wav")
        assert dur == pytest.approx(0.5, abs=1e-4)
        assert (rate, ch, width) == (24000, 1, 2)

    # Second run unchanged: all 3 cache hits, zero API calls
    recorded_calls.clear()
    manifest_2 = run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=client_factory,
    )
    assert recorded_calls == []
    assert all(s["cache_hit"] is True for s in manifest_2["shots"])

    # Changing narrator_pacing invalidates all 3 narration caches
    mutated = copy.deepcopy(storyboard_src)
    mutated["project"]["narrator_pacing"] = "Brisk, energetic."
    storyboard_file.write_text(json.dumps(mutated, ensure_ascii=False), encoding="utf-8")
    manifest_3 = run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=client_factory,
    )
    assert len(recorded_calls) == 3
    assert all(s["cache_hit"] is False for s in manifest_3["shots"])

    log_lines = [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines()]
    assert len(log_lines) == 9
    assert sum(1 for row in log_lines if row["cache_hit"]) == 3


def test_narration_fallback_to_flash_lite_tts_on_quota(tmp_path: Path) -> None:
    storyboard_src = get_sample_storyboard()
    storyboard_file = tmp_path / "storyboard.json"
    storyboard_file.write_text(json.dumps(storyboard_src, ensure_ascii=False), encoding="utf-8")

    narration_dir = tmp_path / "outputs" / "narration"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    pool = ApiKeyPool(
        keys=["FALLBACK_KEY_SLOT_0", "FALLBACK_KEY_SLOT_1"],
        base_delay=0.0,
        max_retries=2,
        sleep_fn=lambda _: None,
    )

    attempted_models: list[str] = []
    pcm_payload = _make_pcm_bytes(duration_s=0.3, sample_rate=24000)

    class FallbackMockModels:
        def generate_content(self, *, model: str, contents, config):
            attempted_models.append(model)
            if model == PRIMARY_TTS_MODEL:
                err = RuntimeError("RESOURCE_EXHAUSTED: 429 quota exceeded")
                setattr(err, "status_code", 429)
                raise err
            return _make_tts_response(pcm_payload)

    def client_factory(_api_key: str):
        return SimpleNamespace(models=FallbackMockModels())

    manifest = run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=client_factory,
    )
    assert PRIMARY_TTS_MODEL in attempted_models
    assert FALLBACK_TTS_MODEL in attempted_models
    assert all(s["model"] == FALLBACK_TTS_MODEL for s in manifest["shots"])

    # Re-running still hits the cache cleanly without hitting Gemini again
    attempted_models.clear()
    manifest_cached = run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=client_factory,
    )
    assert attempted_models == []
    assert all(s["cache_hit"] is True for s in manifest_cached["shots"])
    assert all(s["model"] == FALLBACK_TTS_MODEL for s in manifest_cached["shots"])

    log_text = runs_log.read_text(encoding="utf-8")
    assert "FALLBACK_KEY_SLOT_0" not in log_text
    assert "FALLBACK_KEY_SLOT_1" not in log_text


def test_radio_cut_renders_mp4_with_placeholder_music_and_subtitles(tmp_path: Path) -> None:
    storyboard_src = get_sample_storyboard()
    storyboard_file = tmp_path / "storyboard.json"
    storyboard_file.write_text(json.dumps(storyboard_src, ensure_ascii=False), encoding="utf-8")

    narration_dir = tmp_path / "outputs" / "narration"
    music_dir = tmp_path / "outputs" / "music"
    final_dir = tmp_path / "outputs" / "final"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    pcm_payload = _make_pcm_bytes(duration_s=0.4, sample_rate=24000)

    class MockModels:
        def generate_content(self, *, model: str, contents, config):
            return _make_tts_response(pcm_payload)

    pool = ApiKeyPool(keys=["RADIO_TEST_KEY"], sleep_fn=lambda _: None)
    run_narration_stage(
        storyboard_file,
        output_dir=narration_dir,
        key_pool=pool,
        logger=logger,
        client_factory=lambda _: SimpleNamespace(models=MockModels()),
    )

    summary = run_radio_cut_stage(
        storyboard_file,
        narration_dir=narration_dir,
        music_dir=music_dir,
        final_dir=final_dir,
        logger=logger,
    )

    assert summary["used_placeholder_music"] is True
    assert (music_dir / "placeholder_drone.wav").is_file()
    assert summary["srt_path"].is_file()
    assert summary["output_mp4"].is_file()
    assert summary["output_mp4"].stat().st_size > 1000

    expected_dur = 3 * 0.4 + 2 * BREATH_GAP_S + END_TAIL_PAD_S
    narr_dur, _, _, _ = measure_wav(summary["narration_wav"])
    assert narr_dur == pytest.approx(expected_dur, abs=0.05)

    # Verify video duration using ffmpeg -i (never ffprobe)
    probe = subprocess.run(
        ["ffmpeg", "-i", str(summary["output_mp4"])],
        capture_output=True,
        text=True,
        check=False,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr)
    assert match is not None, f"Could not parse Duration from ffmpeg -i:\n{probe.stderr}"
    parsed_s = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
    assert parsed_s == pytest.approx(expected_dur, abs=0.25)


def test_smoke_test_logs_text_tts_and_ffmpeg(tmp_path: Path) -> None:
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    pool = ApiKeyPool(keys=["SMOKE_SECRET_KEY"], sleep_fn=lambda _: None)
    pcm_payload = _make_pcm_bytes(duration_s=0.3, sample_rate=24000)

    class SmokeMockModels:
        def generate_content(self, *, model: str, contents, config=None):
            if model == SMOKE_TEXT_MODEL:
                return SimpleNamespace(text="OK")
            return _make_tts_response(pcm_payload)

    def mock_cf_get(_url: str, *, headers: dict, timeout: int):
        assert headers["Authorization"] == "Bearer SMOKE_CF_TOKEN"
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "success": True,
                "result": [{"name": "@cf/black-forest-labs/flux-2-klein-4b"}],
            },
        )

    summary = run_smoke_test(
        key_pool=pool,
        logger=logger,
        client_factory=lambda _: SimpleNamespace(models=SmokeMockModels()),
        output_dir=tmp_path / "narration",
        cf_credentials_fn=lambda: ("SMOKE_CF_ACCT", "SMOKE_CF_TOKEN"),
        cf_get_fn=mock_cf_get,
    )
    assert summary["text_reply"] == "OK"
    assert summary["tts_wav"].is_file()
    assert summary["tts_duration_s"] == pytest.approx(0.3, abs=1e-4)
    assert "ffmpeg version" in summary["ffmpeg_version"].lower()
    assert summary["cloudflare_models"] == ["@cf/black-forest-labs/flux-2-klein-4b"]

    entries = [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines()]
    assert [e["stage"] for e in entries] == [
        "smoke_text",
        "smoke_tts",
        "smoke_ffmpeg",
        "smoke_cloudflare",
    ]
    assert all(e["status"] == "ok" for e in entries)
    log_text = runs_log.read_text(encoding="utf-8")
    assert "SMOKE_SECRET_KEY" not in log_text
    assert "SMOKE_CF_TOKEN" not in log_text


def test_narration_language_lock_tigrigna_and_consistent_voice(tmp_path: Path) -> None:
    sb = get_sample_storyboard()
    sb["project"]["language"] = "ti"
    sb["project"]["narrator_voice"] = "Aoede"
    sb_file = tmp_path / "storyboard_ti.json"
    sb_file.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    pcm_payload = _make_pcm_bytes(duration_s=0.3, sample_rate=24000)
    calls: list[dict] = []

    class TigrignaMockModels:
        def generate_content(self, *, model: str, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            return _make_tts_response(pcm_payload)

    run_narration_stage(
        sb_file,
        output_dir=tmp_path / "narration",
        key_pool=ApiKeyPool(keys=["TI_TEST_KEY"], sleep_fn=lambda _: None),
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        client_factory=lambda _: SimpleNamespace(models=TigrignaMockModels()),
    )

    assert len(calls) == 3
    for idx, call in enumerate(calls):
        part = call["contents"][0].parts[0]
        assert part.text == sb["shots"][idx]["narration_text"]
        assert "Speak strictly in Tigrigna (ትግርኛ)" in part.speech_metadata.style
        assert "Do NOT switch to Amharic." in part.speech_metadata.style
        assert (
            call["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
            == "Aoede"
        )


def test_narration_amharic_director_lock_consistent_voice_and_cache_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for lang_val in ("am", "Amharic", "አማርኛ"):
        assert build_language_lock_instruction(lang_val) == AMHARIC_LOCK_INSTRUCTION

    sb_data = get_sample_storyboard()
    base_shots = list(sb_data["shots"])
    sb_data["shots"] = []
    for idx in range(8):
        shot_copy = dict(base_shots[idx % len(base_shots)])
        shot_copy["id"] = f"shot_{idx + 1:02d}"
        shot_copy["seed"] = 4101 + idx
        shot_copy["narration_text"] = f"{shot_copy['narration_text']} ({idx + 1})"
        sb_data["shots"].append(shot_copy)
    sb_file = tmp_path / "storyboard.json"
    sb_file.write_text(json.dumps(sb_data, ensure_ascii=False), encoding="utf-8")

    pcm_payload = _make_pcm_bytes(duration_s=0.35, sample_rate=24000)
    calls: list[dict] = []

    class AmharicMockModels:
        def generate_content(self, *, model: str, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            return _make_tts_response(pcm_payload)

    narration_dir = tmp_path / "narration"
    run_narration_stage(
        sb_file,
        output_dir=narration_dir,
        key_pool=ApiKeyPool(keys=["AM_TEST_KEY"], sleep_fn=lambda _: None),
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        client_factory=lambda _: SimpleNamespace(models=AmharicMockModels()),
    )

    assert len(calls) == 8
    voices_used = {
        call["config"].speech_config.voice_config.prebuilt_voice_config.voice_name
        for call in calls
    }
    assert voices_used == {sb_data["project"]["narrator_voice"]}
    seeds_used = {call["config"].seed for call in calls}
    temps_used = {call["config"].temperature for call in calls}
    styles_used = {call["contents"][0].parts[0].speech_metadata.style for call in calls}
    assert seeds_used == {DEFAULT_TTS_SEED}
    assert temps_used == {DEFAULT_TTS_TEMPERATURE}
    assert len(styles_used) == 1
    for idx, call in enumerate(calls):
        part = call["contents"][0].parts[0]
        assert part.text == sb_data["shots"][idx]["narration_text"]
        assert AMHARIC_LOCK_INSTRUCTION in part.speech_metadata.style
        assert AMHARIC_TONE_DIRECTION in part.speech_metadata.style

    # Updating the language-lock prefix invalidates the narration cache even for identical text/language
    calls.clear()
    monkeypatch.setattr(
        "pipeline.stage_narration.build_language_lock_instruction",
        lambda _lang: AMHARIC_LOCK_INSTRUCTION + " Strictly Addis Ababa dialect.",
    )
    manifest_2 = run_narration_stage(
        sb_file,
        output_dir=narration_dir,
        key_pool=ApiKeyPool(keys=["AM_TEST_KEY"], sleep_fn=lambda _: None),
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        client_factory=lambda _: SimpleNamespace(models=AmharicMockModels()),
    )
    assert len(calls) == 8
    assert all(s["cache_hit"] is False for s in manifest_2["shots"])


def test_narration_normalizes_loudness_across_shots(tmp_path: Path) -> None:
    from array import array
    import math

    sb = get_sample_storyboard()
    sb_file = tmp_path / "storyboard.json"
    sb_file.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    # Quiet, medium, and loud PCM payloads for shot_01, shot_02, shot_03
    amplitudes = [350, 2200, 18000]
    call_idx = 0

    def _amp_pcm(amp: int, dur_s: float = 0.4) -> bytes:
        n_frames = int(round(dur_s * DEFAULT_SAMPLE_RATE))
        samples = array(
            "h",
            (amp if (i // 30) % 2 == 0 else -amp for i in range(n_frames)),
        )
        return samples.tobytes()

    class VariableGainModels:
        def generate_content(self, *, model: str, contents, config):
            nonlocal call_idx
            pcm = _amp_pcm(amplitudes[call_idx % len(amplitudes)])
            call_idx += 1
            return _make_tts_response(pcm)

    out_dir = tmp_path / "narration"
    manifest = run_narration_stage(
        sb_file,
        output_dir=out_dir,
        key_pool=ApiKeyPool(keys=["NORM_TEST_KEY"], sleep_fn=lambda _: None),
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        client_factory=lambda _: SimpleNamespace(models=VariableGainModels()),
    )

    rms_values: list[float] = []
    for entry in manifest["shots"]:
        with wave.open(entry["wav_path"], "rb") as wf:
            arr = array("h")
            arr.frombytes(wf.readframes(wf.getnframes()))
            rms = math.sqrt(sum(s * s for s in arr) / len(arr))
            rms_values.append(rms)

    # Disparity compressed from 51x (34 dB) to within ~1.05x (< 0.5 dB)
    assert max(rms_values) / min(rms_values) < 1.15


def test_narration_quota_exhaustion_uses_edge_tts_fallback_and_logs(tmp_path: Path) -> None:
    root_sb = json.loads(Path("storyboard.json").read_text(encoding="utf-8"))
    sb_file = tmp_path / "storyboard.json"
    sb_file.write_text(json.dumps(root_sb, ensure_ascii=False), encoding="utf-8")

    pcm_payload = _make_pcm_bytes(duration_s=0.4, sample_rate=24000)
    edge_wav = pcm_to_wav_bytes(_make_pcm_bytes(duration_s=0.6, sample_rate=24000))
    runs_log = tmp_path / "runs.jsonl"
    secret_key = "GEMINI_QUOTA_SECRET_KEY_777"

    class PartialQuotaModels:
        def generate_content(self, *, model: str, contents, config):
            text = contents[0].parts[0].text
            if text in {
                root_sb["shots"][6]["narration_text"],
                root_sb["shots"][7]["narration_text"],
            }:
                err = RuntimeError(f"429 RESOURCE_EXHAUSTED for {secret_key}")
                setattr(err, "status_code", 429)
                raise err
            return _make_tts_response(pcm_payload)

    edge_calls: list[tuple[str, str, str]] = []

    def mock_edge_tts(text: str, lang: str, pref_v: str) -> tuple[bytes, str]:
        edge_calls.append((text, lang, pref_v))
        return edge_wav, "am-ET-MekdesNeural"

    out_dir = tmp_path / "narration"
    manifest = run_narration_stage(
        sb_file,
        output_dir=out_dir,
        key_pool=ApiKeyPool(keys=[secret_key], max_retries=0, sleep_fn=lambda _: None),
        logger=RunLogger(log_path=runs_log),
        client_factory=lambda _: SimpleNamespace(models=PartialQuotaModels()),
        edge_tts_fn=mock_edge_tts,
    )

    assert len(manifest["shots"]) == 8
    assert len(edge_calls) == 2
    assert (out_dir / "shot_07.wav").is_file()
    assert (out_dir / "shot_08.wav").is_file()
    assert manifest["shots"][6]["model"] == "edge-tts:am-ET-MekdesNeural"
    assert manifest["shots"][7]["model"] == "edge-tts:am-ET-MekdesNeural"

    log_text = runs_log.read_text(encoding="utf-8")
    assert secret_key not in log_text
    records = [json.loads(ln) for ln in log_text.splitlines()]
    fb_rows = [r for r in records if r["shot_id"] in {"shot_07", "shot_08"}]
    assert len(fb_rows) == 2
    for row in fb_rows:
        assert row["status"] == "ok"
        assert row["params"]["fallback"] is True
        assert row["params"]["fallback_reason"] == "gemini_tts_quota_exhausted_edge_tts_fallback"
        assert "RESOURCE_EXHAUSTED" in row["params"]["upstream_error"]


def test_narration_quota_exhaustion_falls_back_to_silent_wav_when_edge_tts_unavailable(
    tmp_path: Path,
) -> None:
    root_sb = json.loads(Path("storyboard.json").read_text(encoding="utf-8"))
    sb_file = tmp_path / "storyboard.json"
    sb_file.write_text(json.dumps(root_sb, ensure_ascii=False), encoding="utf-8")

    pcm_payload = _make_pcm_bytes(duration_s=0.4, sample_rate=24000)
    runs_log = tmp_path / "runs.jsonl"
    secret_key = "GEMINI_SILENT_SECRET_999"

    class PartialQuotaModels:
        def generate_content(self, *, model: str, contents, config):
            text = contents[0].parts[0].text
            if text in {
                root_sb["shots"][6]["narration_text"],
                root_sb["shots"][7]["narration_text"],
            }:
                err = RuntimeError(f"429 RESOURCE_EXHAUSTED with {secret_key}")
                setattr(err, "status_code", 429)
                raise err
            return _make_tts_response(pcm_payload)

    def missing_edge_tts(_text: str, _lang: str, _pref: str):
        raise ImportError("No module named 'edge_tts'")

    out_dir = tmp_path / "narration"
    manifest = run_narration_stage(
        sb_file,
        output_dir=out_dir,
        key_pool=ApiKeyPool(keys=[secret_key], max_retries=0, sleep_fn=lambda _: None),
        logger=RunLogger(log_path=runs_log),
        client_factory=lambda _: SimpleNamespace(models=PartialQuotaModels()),
        edge_tts_fn=missing_edge_tts,
    )

    assert len(manifest["shots"]) == 8
    for idx in (6, 7):
        sid = root_sb["shots"][idx]["id"]
        wav_path = out_dir / f"{sid}.wav"
        assert wav_path.is_file()
        dur, rate, ch, width = measure_wav(wav_path)
        assert dur == pytest.approx(float(root_sb["shots"][idx]["duration_s"]) - 0.35, abs=0.05)
        assert (rate, ch, width) == (24000, 1, 2)
        assert manifest["shots"][idx]["model"] == "local-silence-fallback"

    log_text = runs_log.read_text(encoding="utf-8")
    assert secret_key not in log_text
    records = [json.loads(ln) for ln in log_text.splitlines()]
    fb_rows = [r for r in records if r["shot_id"] in {"shot_07", "shot_08"}]
    assert all(
        r["params"]["fallback_reason"] == "gemini_tts_quota_exhausted_local_silence_fallback"
        for r in fb_rows
    )


def test_narration_503_triggers_lite_failover_and_local_fallback(tmp_path: Path) -> None:
    sb = get_sample_storyboard()
    sb_file = tmp_path / "storyboard.json"
    sb_file.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    pcm_payload = _make_pcm_bytes(duration_s=0.35, sample_rate=24000)
    edge_wav = pcm_to_wav_bytes(_make_pcm_bytes(duration_s=0.45, sample_rate=24000))
    runs_log = tmp_path / "runs.jsonl"
    model_attempts: list[tuple[str, str]] = []

    class Transient503Models:
        def generate_content(self, *, model: str, contents, config):
            text = contents[0].parts[0].text
            model_attempts.append((model, text))
            if text == sb["shots"][0]["narration_text"] and model == FALLBACK_TTS_MODEL:
                return _make_tts_response(pcm_payload)
            err = RuntimeError("503 UNAVAILABLE: model overloaded")
            setattr(err, "status_code", 503)
            raise err

    def mock_edge_tts(_text: str, _lang: str, _pref: str) -> tuple[bytes, str]:
        return edge_wav, "am-ET-MekdesNeural"

    out_dir = tmp_path / "narration"
    manifest = run_narration_stage(
        sb_file,
        output_dir=out_dir,
        key_pool=ApiKeyPool(keys=["TEST_503_KEY"], max_retries=0, sleep_fn=lambda _: None),
        logger=RunLogger(log_path=runs_log),
        client_factory=lambda _: SimpleNamespace(models=Transient503Models()),
        edge_tts_fn=mock_edge_tts,
    )

    assert len(manifest["shots"]) == 3
    # shot_01 failed 503 on primary -> succeeded via lite-tts failover
    assert manifest["shots"][0]["model"] == FALLBACK_TTS_MODEL
    assert "fallback_reason" not in manifest["shots"][0]
    assert (PRIMARY_TTS_MODEL, sb["shots"][0]["narration_text"]) in model_attempts
    assert (FALLBACK_TTS_MODEL, sb["shots"][0]["narration_text"]) in model_attempts

    # shot_02 & shot_03 failed 503 on both primary & lite -> local fallback + fallback_reason in timings.json
    timings = json.loads((out_dir / "timings.json").read_text(encoding="utf-8"))
    for idx in (1, 2):
        assert manifest["shots"][idx]["model"] == "edge-tts:am-ET-MekdesNeural"
        assert timings["shots"][idx]["fallback_reason"] == "gemini_tts_quota_exhausted_edge_tts_fallback"
        assert (out_dir / f"shot_0{idx + 1}.wav").is_file()
