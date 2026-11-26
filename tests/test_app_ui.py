"""Unit tests for app.py storyboard schema sanitization and 60-90s duration normalization."""

from __future__ import annotations

import copy
import io
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

import app
from pipeline.key_pool import ApiKeyPool
from pipeline.logger import RunLogger
from tests.fixtures import get_sample_storyboard


def _make_n_shot_payload(n_shots: int, per_shot_s: float) -> dict:
    base = get_sample_storyboard()
    shots = []
    for i in range(n_shots):
        s = copy.deepcopy(base["shots"][i % 3])
        s["id"] = f"shot_{i + 1:02d}"
        s["duration_s"] = per_shot_s
        s["seed"] = 1000 + i
        shots.append(s)
    base["shots"] = shots
    return base


def test_normalize_durations_upscales_short_storyboard_to_64_78s() -> None:
    payload = _make_n_shot_payload(8, 5.0)  # 40s < 62s
    out = app._normalize_storyboard_durations(payload)
    durs = [s["duration_s"] for s in out["shots"]]
    total = sum(durs)
    assert 64.0 <= total <= 78.0
    assert all(5.0 <= d <= 10.0 for d in durs)
    assert out["music"]["duration_s"] == round(total + 4.0, 1)


def test_normalize_durations_downscales_long_storyboard_to_64_78s() -> None:
    payload = _make_n_shot_payload(10, 12.0)  # 120s > 80s
    out = app._normalize_storyboard_durations(payload)
    durs = [s["duration_s"] for s in out["shots"]]
    total = sum(durs)
    assert 64.0 <= total <= 78.0
    assert all(5.0 <= d <= 10.0 for d in durs)
    assert out["music"]["duration_s"] == round(total + 4.0, 1)


def test_normalize_durations_preserves_in_range_storyboard() -> None:
    payload = _make_n_shot_payload(9, 8.0)  # 72s already in [62, 80]
    out = app._normalize_storyboard_durations(payload)
    durs = [s["duration_s"] for s in out["shots"]]
    assert durs == [8.0] * 9
    assert out["music"]["duration_s"] == 76.0


def test_sanitize_schema_strips_additional_properties_and_exclusive_minimum() -> None:
    sanitized = app._build_gemini_storyboard_schema()
    text = str(sanitized)
    assert "additionalProperties" not in text
    assert "additional_properties" not in text
    assert "exclusiveMinimum" not in text
    assert sanitized["properties"]["shots"]["minItems"] == 8
    assert sanitized["properties"]["shots"]["maxItems"] == 10


def test_run_film_pipeline_always_uses_auto_mode_and_banners(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb_path = tmp_path / "storyboard.json"
    calls: list[Path] = []

    monkeypatch.setattr("app.run_pipeline", lambda p, **_kw: calls.append(p) or {})
    app._run_film_pipeline(sb_path)
    assert calls == [sb_path]

    app_text = Path("app.py").read_text(encoding="utf-8")
    assert "motion_engine_radio" not in app_text
    assert "MOTION_ENGINE_OPTIONS" not in app_text

    assert app._build_motion_result_banner(8, 0) == (
        "success",
        "Motion Engine Used: Kaggle Wan 2.2 (AI Video — all shots)",
    )
    assert app._build_motion_result_banner(
        5, 3, "kaggle_partial_output"
    ) == (
        "info",
        "Motion Engine Used: Kaggle Wan 2.2 (5/8 shots) + Local FFmpeg Fallback (3/8 shots) — Kaggle completed partial clips; remaining shots rendered locally",
    )
    assert app._build_motion_result_banner(
        0, 8, "kaggle_gpu_quota_exhausted"
    ) == (
        "warning",
        "Motion Engine Used: Local FFmpeg Fallback (8/8 shots) — Kaggle's 30-hour weekly GPU quota is finished",
    )
    assert app._build_motion_result_banner(
        0, 8, "kaggle_auth_error", raw_detail="Missing Kaggle API credentials (KAGGLE_USERNAME / KAGGLE_KEY)."
    ) == (
        "warning",
        "Motion Engine Used: Local FFmpeg Fallback (8/8 shots) — Kaggle API not configured",
    )


def test_save_user_reference_and_gemini_vision_extract_and_fallback(tmp_path: Path) -> None:
    img = Image.new("RGB", (64, 64), color=(180, 120, 60))
    jpg_buf = io.BytesIO()
    img.save(jpg_buf, format="JPEG")

    ref_out = tmp_path / "outputs" / "refs" / "user_reference.png"
    saved = app.save_user_reference_image(jpg_buf.getvalue(), output_path=ref_out)
    assert saved == ref_out
    assert saved.is_file()
    with Image.open(saved) as loaded:
        assert loaded.format == "PNG"

    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    pool = ApiKeyPool(keys=["VISION_TEST_KEY"], sleep_fn=lambda _: None)

    class OkVisionModels:
        def generate_content(self, *, model: str, contents):
            assert len(contents) == 2
            return SimpleNamespace(
                text="Handwoven cream cotton shawl with warm amber rim light. Rich earth palette with calm nostalgic mood."
            )

    note = app.extract_reference_style_note(
        saved,
        key_pool=pool,
        client_factory=lambda _k: SimpleNamespace(models=OkVisionModels()),
        logger=logger,
    )
    assert note is not None
    assert "cotton shawl" in note

    # Fallback returns None cleanly when Gemini Vision hits quota / errors
    class FailingVisionModels:
        def generate_content(self, *, model: str, contents):
            err = RuntimeError("429 RESOURCE_EXHAUSTED")
            setattr(err, "status_code", 429)
            raise err

    fallback_pool = ApiKeyPool(
        keys=["VISION_QUOTA_KEY"],
        max_retries=0,
        sleep_fn=lambda _: None,
    )
    fallback_note = app.extract_reference_style_note(
        saved,
        key_pool=fallback_pool,
        client_factory=lambda _k: SimpleNamespace(models=FailingVisionModels()),
        logger=logger,
    )
    assert fallback_note is None


def test_save_multi_refs_upload(tmp_path: Path) -> None:
    img1 = Image.new("RGB", (32, 32), color=(100, 140, 180))
    img2 = Image.new("RGB", (32, 32), color=(200, 120, 80))
    b1, b2 = io.BytesIO(), io.BytesIO()
    img1.save(b1, format="PNG")
    img2.save(b2, format="JPEG")

    refs_dir = tmp_path / "outputs" / "references"
    mirror_dir = tmp_path / "outputs" / "refs"
    saved_refs = app.save_user_reference_images(
        [b1.getvalue(), b2.getvalue()],
        refs_dir=refs_dir,
        mirror_refs_dir=mirror_dir,
    )
    assert [p.name for p in saved_refs] == ["user_ref_1.png", "user_ref_2.png"]
    assert all(p.is_file() for p in saved_refs)
    assert all((mirror_dir / p.name).is_file() for p in saved_refs)

    # Re-uploading fewer files removes stale user_ref_*.png beyond the new upload count
    reduced_refs = app.save_user_reference_images(
        [b1.getvalue()],
        refs_dir=refs_dir,
        mirror_refs_dir=mirror_dir,
    )
    assert [p.name for p in reduced_refs] == ["user_ref_1.png"]
    assert (refs_dir / "user_ref_1.png").is_file()
    assert (mirror_dir / "user_ref_1.png").is_file()
    assert (mirror_dir / "character_sheet.png").is_file()
    assert (mirror_dir / "character_sheet.png.meta.json").is_file()
    assert not (refs_dir / "user_ref_2.png").exists()
    assert not (mirror_dir / "user_ref_2.png").exists()

    # stage_keyframes must preserve the user-seeded character_sheet.png instead of overwriting it
    from pipeline.logger import RunLogger
    from pipeline.stage_keyframes import run_keyframes_stage

    sb = _make_n_shot_payload(3, 8.0)
    sb["shots"][0]["use_reference"] = False
    sb["shots"][1]["use_reference"] = True
    sb["shots"][2]["use_reference"] = False
    sb_file = tmp_path / "sb.json"
    sb_file.write_text(app.json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    kf_posts: list[tuple[str, list]] = []

    def mock_cf_post(url: str, *, files=None, **_kwargs):
        kf_posts.append((url, files or []))
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), color=(10, 20, 30)).save(buf, format="PNG")
        return SimpleNamespace(
            status_code=200,
            headers={"content-type": "image/png"},
            content=buf.getvalue(),
        )

    kf_summary = run_keyframes_stage(
        sb_file,
        refs_dir=mirror_dir,
        keyframes_dir=tmp_path / "kf_seeded",
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        credentials_fn=lambda: ("CF_ACCT", "CF_TOK"),
        post_fn=mock_cf_post,
        sleep_fn=lambda _: None,
    )
    assert kf_summary["reference_sheet"].model == "user_upload"
    assert kf_summary["reference_sheet"].cache_hit is True
    assert (mirror_dir / "character_sheet.png").read_bytes() == (mirror_dir / "user_ref_1.png").read_bytes()
    assert len(kf_posts) == 3  # Only shots called; Step A character_sheet skipped generation


def test_language_map_and_reconcile_character_references() -> None:
    assert app.LANGUAGE_MAP == {
        "English": "en",
        "Amharic (አማርኛ)": "am",
        "Tigrigna (ትግርኛ)": "ti",
    }

    payload = _make_n_shot_payload(4, 17.5)
    payload["project"]["character_profiles"] = [
        {
            "key": "father",
            "label": "Father",
            "description": "Young Ethiopian man in early 20s, thin mustache, dark-rimmed glasses",
            "reference_image": "",
        },
        {
            "key": "mother",
            "label": "Mother",
            "description": "Young Ethiopian woman in early 20s, parted black hair, white netela shawl",
            "reference_image": "",
        },
    ]
    payload["shots"][0]["characters"] = ["father"]
    payload["shots"][1]["characters"] = ["mother"]
    payload["shots"][2]["characters"] = ["father", "mother"]
    payload["shots"][3]["characters"] = []
    payload["shots"][3]["use_reference"] = False

    reconciled = app._reconcile_storyboard_characters(
        payload,
        reference_profiles=[
            {
                "filename": "user_ref_1.png",
                "role_label": "Father",
                "visual_profile": "warm deep-brown skin, earth-toned collared shirt",
            },
            {
                "filename": "user_ref_2.png",
                "role_label": "Mother",
                "visual_profile": "soft cotton dress with warm golden sunlight",
            },
        ],
    )

    bible = reconciled["project"]["character_bible"]
    assert "Father:" in bible and "Mother:" in bible
    assert "earth-toned collared shirt" in bible
    assert "soft cotton dress" in bible

    assert reconciled["shots"][0]["reference_images"] == ["user_ref_1.png"]
    assert reconciled["shots"][0]["use_reference"] is True
    assert reconciled["shots"][1]["reference_images"] == ["user_ref_2.png"]
    assert reconciled["shots"][1]["use_reference"] is True
    assert reconciled["shots"][2]["reference_images"] == ["user_ref_1.png", "user_ref_2.png"]
    assert reconciled["shots"][2]["use_reference"] is True
    assert reconciled["shots"][3]["reference_images"] == []
    assert reconciled["shots"][3]["use_reference"] is False

    app.validate_storyboard_data(reconciled)


def test_backup_split_narrative_clear_stale_and_pillow_alignment(tmp_path: Path) -> None:
    sb_src = _make_n_shot_payload(8, 8.5)
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text('{"old": true}', encoding="utf-8")

    bak = app.backup_storyboard(sb_path)
    assert bak is not None and bak.is_file()
    assert bak.name.startswith("storyboard.bak.")
    assert bak.read_text(encoding="utf-8") == '{"old": true}'

    narrative = (
        "My grandmother walked at dawn along the misty ridge. "
        "She carried roasted coffee beans to market in Dessie. "
        "Neighbors greeted her warmly beneath the acacia trees. "
        "Her quiet laughter echoed across the stone courtyard."
    )
    split_sb = app.split_narrative_into_shots(
        narrative,
        base_storyboard=sb_src,
        language_code="en",
        voice_name="Aoede",
        voice_tone="Warm",
    )
    assert len(split_sb["shots"]) == 8
    total_s = sum(s["duration_s"] for s in split_sb["shots"])
    assert 64.0 <= total_s <= 78.0
    assert "grandmother" in split_sb["shots"][0]["narration_text"].lower()
    assert split_sb["shots"][0]["seed"] >= 6101
    assert all(s.get("reference_images") == [] for s in split_sb["shots"])

    # Preserve narration, keyframes, music; remove only stale shots/*.mp4 & final/*.mp4
    narr = tmp_path / "outputs" / "narration"
    kf = tmp_path / "outputs" / "keyframes"
    mus = tmp_path / "outputs" / "music"
    shots = tmp_path / "outputs" / "shots"
    final = tmp_path / "outputs" / "final"
    for d in (narr, kf, mus, shots, final):
        d.mkdir(parents=True, exist_ok=True)
    keep_wav = narr / "shot_01.wav"
    keep_kf = kf / "shot_01.png"
    keep_mus = mus / "fallback_score.wav"
    stale_shot = shots / "shot_01.mp4"
    stale_final = final / "film_9x16.mp4"
    keep_wav.write_bytes(b"wav")
    Image.new("RGB", (64, 64), color=(30, 80, 180)).save(keep_kf, format="PNG")
    keep_mus.write_bytes(b"mus")
    stale_shot.write_bytes(b"mp4")
    stale_final.write_bytes(b"mp4")

    app.clear_stale_video_renders(shots_dir=shots, final_dir=final)
    assert keep_wav.is_file()
    assert keep_kf.is_file()
    assert keep_mus.is_file()
    assert not stale_shot.exists()
    assert not stale_final.exists()

    # Pillow alignment blends color/tone into outputs/references/aligned without modifying keep_kf
    orig_kf_bytes = keep_kf.read_bytes()
    ref_img = tmp_path / "outputs" / "references" / "user_ref_1.png"
    ref_img.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(230, 150, 40)).save(ref_img, format="PNG")
    aligned_out = tmp_path / "outputs" / "references" / "aligned" / "shot_01.png"
    app.align_keyframe_to_reference(keep_kf, ref_img, aligned_out, strength=0.75)

    assert keep_kf.read_bytes() == orig_kf_bytes
    assert aligned_out.is_file()
    with Image.open(aligned_out) as out_im, Image.open(keep_kf) as src_im:
        assert out_im.getpixel((10, 10))[0] > src_im.getpixel((10, 10))[0]


def test_bounded_retry_falls_back_immediately_on_503_429_401() -> None:
    delays: list[float] = []
    calls = 0

    def always_503() -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("503 UNAVAILABLE")

    res_503 = app.run_with_bounded_retry(
        always_503,
        max_retries=1,
        backoff_s=0.2,
        fallback_fn=lambda exc: f"disk:{exc}",
        sleep_fn=delays.append,
    )
    assert calls == 2
    assert delays == [0.2]
    assert res_503 == "disk:503 UNAVAILABLE"

    # 401 should fall back immediately with zero retries
    delays.clear()
    calls = 0

    def fail_401() -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("401 Unauthorized")

    res_401 = app.run_with_bounded_retry(
        fail_401,
        max_retries=2,
        backoff_s=0.5,
        fallback_fn=lambda _e: "fallback_ok",
        sleep_fn=delays.append,
    )
    assert calls == 1
    assert delays == []
    assert res_401 == "fallback_ok"


def test_narration_needs_refresh_detects_mismatched_text_and_defaults(tmp_path: Path) -> None:
    sb = _make_n_shot_payload(3, 8.0)
    narr_dir = tmp_path / "narration"
    narr_dir.mkdir(parents=True, exist_ok=True)
    for shot in sb["shots"]:
        (narr_dir / f"{shot['id']}.wav").write_bytes(b"RIFF")

    (narr_dir / "timings.json").write_text(
        app.json.dumps(
            {
                "language": sb["project"]["language"],
                "shots": [
                    {"shot_id": s["id"], "narration_text": s["narration_text"]}
                    for s in sb["shots"]
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert app._narration_needs_refresh(sb, narration_dir=narr_dir) is False

    # Mutating a shot's narration text triggers narration refresh
    sb["shots"][1]["narration_text"] = "Brand new narrative line for shot 2."
    assert app._narration_needs_refresh(sb, narration_dir=narr_dir) is True

    app_text = Path("app.py").read_text(encoding="utf-8")
    assert "Re-assemble current storyboard locally (no API calls)" in app_text
    assert "render_9x16: bool = True" in app_text
    assert "render_16x9: bool = True" in app_text
    assert "align_strength: float = 0.0" in app_text


def test_render_local_film_fast_calls_keyframes_stage_with_bounded_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wave

    from pipeline.logger import RunLogger

    sb = _make_n_shot_payload(3, 8.0)
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(app.json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    narr_dir = tmp_path / "outputs" / "narration"
    kf_dir = tmp_path / "outputs" / "keyframes"
    shots_dir = tmp_path / "outputs" / "shots"
    music_dir = tmp_path / "outputs" / "music"
    final_dir = tmp_path / "outputs" / "final"
    refs_dir = tmp_path / "outputs" / "refs"
    references_dir = tmp_path / "outputs" / "references"
    aligned_dir = references_dir / "aligned"
    for d in (narr_dir, kf_dir, shots_dir, music_dir, final_dir, refs_dir, references_dir, aligned_dir):
        d.mkdir(parents=True, exist_ok=True)

    timings_shots = []
    for s in sb["shots"]:
        sid = s["id"]
        wav_p = narr_dir / f"{sid}.wav"
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00\x00" * 2400)
        Image.new("RGB", (64, 64), color=(90, 120, 150)).save(kf_dir / f"{sid}.png", format="PNG")
        timings_shots.append({"shot_id": sid, "narration_text": s["narration_text"]})
    (narr_dir / "timings.json").write_text(
        app.json.dumps({"language": sb["project"]["language"], "shots": timings_shots}, ensure_ascii=False),
        encoding="utf-8",
    )
    (music_dir / "fallback_score.wav").write_bytes(b"RIFF")

    monkeypatch.setattr(app, "NARRATION_DIR", narr_dir)
    monkeypatch.setattr(app, "KEYFRAMES_DIR", kf_dir)
    monkeypatch.setattr(app, "SHOTS_DIR", shots_dir)
    monkeypatch.setattr(app, "MUSIC_DIR", music_dir)
    monkeypatch.setattr(app, "FINAL_DIR", final_dir)
    monkeypatch.setattr(app, "REFS_DIR", refs_dir)
    monkeypatch.setattr(app, "REFERENCES_DIR", references_dir)
    monkeypatch.setattr(app, "ALIGNED_KEYFRAMES_DIR", aligned_dir)
    monkeypatch.setattr(app, "ensure_output_dirs", lambda: None)
    monkeypatch.setattr(app, "RunLogger", lambda: RunLogger(log_path=tmp_path / "runs.jsonl"))
    monkeypatch.setattr(
        app,
        "_render_ken_burns_clip_at_size",
        lambda _img, out_p, **_kw: out_p.write_bytes(b"mp4"),
    )
    monkeypatch.setattr(app, "get_video_duration_s", lambda _p: 0.45)
    monkeypatch.setattr(
        app,
        "build_mastered_audio",
        lambda _tl, *, output_wav, **_kw: output_wav.write_bytes(b"RIFF") or output_wav,
    )
    monkeypatch.setattr(
        app,
        "export_aspect_film",
        lambda _tl, *, output_mp4, **_kw: output_mp4.write_bytes(b"mp4") or output_mp4,
    )

    kf_calls: list[Path] = []
    messages: list[str] = []

    def failing_keyframes(sb_arg: Path):
        kf_calls.append(sb_arg)
        raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr(app, "run_keyframes_stage", failing_keyframes)

    user_ref_p = refs_dir / "user_ref_1.png"
    Image.new("RGB", (64, 64), color=(210, 120, 40)).save(user_ref_p, format="PNG")

    res = app.render_local_film_fast(
        sb_path,
        reference_image_path=user_ref_p,
        align_strength=0.55,
        regenerate_keyframes=True,
        allow_narration_api=True,
        status_callback=messages.append,
    )
    assert len(kf_calls) == 1
    assert res["keyframes_warning"] is not None
    assert "401" in res["keyframes_warning"]
    assert any("Archived previous story keyframes" in m for m in messages)
    assert any("Fresh FLUX keyframes could not be generated" in m for m in messages)
    # Old shot_01.png..shot_03.png moved into _prev_* archive instead of remaining as fresh keyframes
    archived_dirs = list(kf_dir.glob("_prev_*"))
    assert len(archived_dirs) == 1
    assert (archived_dirs[0] / "shot_01.png").is_file()
    assert list(kf_dir.glob("shot_*.png")) == []
    assert [p.name for p in res["exported"]] == ["film_9x16.mp4", "film_16x9.mp4"]
    assert all(p.is_file() for p in res["exported"])

    # Offline local re-assemble path must never invoke run_keyframes_stage or show keyframe warnings
    kf_calls.clear()
    res_local = app.render_local_film_fast(
        sb_path,
        regenerate_keyframes=False,
        allow_narration_api=False,
    )
    assert kf_calls == []
    assert res_local["keyframes_warning"] is None
