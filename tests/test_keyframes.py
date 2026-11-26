"""Unit tests for Cloudflare Workers AI keyframe & reference sheet generation."""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from pipeline.logger import RunLogger
from pipeline.stage_keyframes import (
    FLUX1_SCHNELL_MODEL,
    compose_prompt,
    main as keyframes_main,
    run_keyframes_stage,
)
from tests.fixtures import get_sample_storyboard


def _make_png_bytes(color: tuple[int, int, int] = (20, 90, 140), fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _json_image_response(image_bytes: bytes, status_code: int = 200) -> SimpleNamespace:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {"success": True, "result": {"image": b64}}
    return SimpleNamespace(
        status_code=status_code,
        headers={"Content-Type": "application/json"},
        content=json.dumps(payload).encode("utf-8"),
        text=json.dumps(payload),
        json=lambda: payload,
    )


def _raw_image_response(image_bytes: bytes, content_type: str = "image/jpeg") -> SimpleNamespace:
    return SimpleNamespace(
        status_code=200,
        headers={"Content-Type": content_type},
        content=image_bytes,
        text="",
    )


def _error_response(status_code: int, message: str) -> SimpleNamespace:
    return SimpleNamespace(
        status_code=status_code,
        headers={"Content-Type": "application/json"},
        content=message.encode("utf-8"),
        text=message,
        json=lambda: {"success": False, "errors": [message]},
    )


def test_keyframes_reference_conditioning_flux2_multipart_and_flux1_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_TEST_ACCT_01")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "CF_SUPER_SECRET_TOKEN_XYZ")

    sb = get_sample_storyboard()
    # Use flux-1-schnell on shot_01 (use_reference=False), flux-2-klein-4b on shot_02 (use_reference=True),
    # and flux-2-klein-9b on shot_03 (use_reference=True).
    sb["shots"][0]["image_model"] = FLUX1_SCHNELL_MODEL
    sb["shots"][0]["use_reference"] = False
    sb["shots"][1]["image_model"] = "@cf/black-forest-labs/flux-2-klein-4b"
    sb["shots"][1]["use_reference"] = True
    sb["shots"][2]["image_model"] = "@cf/black-forest-labs/flux-2-klein-9b"
    sb["shots"][2]["use_reference"] = True

    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    refs_dir = tmp_path / "outputs" / "refs"
    kf_dir = tmp_path / "outputs" / "keyframes"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    ref_png = _make_png_bytes((200, 140, 40), fmt="PNG")
    shot1_jpg = _make_png_bytes((10, 120, 80), fmt="JPEG")
    shot2_png = _make_png_bytes((180, 60, 40), fmt="PNG")
    shot3_png = _make_png_bytes((90, 40, 170), fmt="PNG")

    recorded_posts: list[dict] = []

    def mock_post(url: str, *, headers: dict, files=None, json=None, timeout: float = 120.0):
        assert headers["Authorization"] == "Bearer CF_SUPER_SECRET_TOKEN_XYZ"
        recorded_posts.append({"url": url, "files": files, "json": json})
        call_idx = len(recorded_posts)
        if call_idx == 1:
            return _json_image_response(ref_png)
        if call_idx == 2:
            # Return raw JPEG bytes for FLUX.1 schnell; stage must convert/save valid PNG.
            return _raw_image_response(shot1_jpg, content_type="image/jpeg")
        if call_idx == 3:
            return _json_image_response(shot2_png)
        return _json_image_response(shot3_png)

    summary = run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=logger,
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )

    assert len(recorded_posts) == 4
    ref_file = refs_dir / "character_sheet.png"
    assert ref_file.is_file()
    assert summary["reference_sheet"].cache_hit is False

    # 1) Reference sheet uses FLUX.2 multipart without input_image_0
    ref_call = recorded_posts[0]
    assert ref_call["url"].endswith("/ai/run/@cf/black-forest-labs/flux-2-klein-4b")
    assert ref_call["json"] is None
    ref_fields = {name: val for name, val in ref_call["files"]}
    assert ref_fields["width"] == (None, "1024")
    assert ref_fields["height"] == (None, "1024")
    assert sb["project"]["character_sheet_prompt"] in ref_fields["prompt"][1]
    assert sb["project"]["style_block"] in ref_fields["prompt"][1]
    assert "input_image_0" not in ref_fields

    # 2) shot_01 uses FLUX.1 schnell JSON payload (prompt, seed, num_steps) and raw bytes -> PNG
    s1_call = recorded_posts[1]
    assert s1_call["url"].endswith(f"/ai/run/{FLUX1_SCHNELL_MODEL}")
    assert s1_call["files"] is None
    assert s1_call["json"]["seed"] == sb["shots"][0]["seed"]
    assert s1_call["json"]["num_steps"] == 4
    assert sb["shots"][0]["image_prompt"] in s1_call["json"]["prompt"]
    assert sb["project"]["style_block"] in s1_call["json"]["prompt"]
    with Image.open(kf_dir / "shot_01.png") as img1:
        assert img1.format == "PNG"

    # 3) shot_02 & shot_03 use FLUX.2 multipart WITH input_image_0 matching character_sheet.png
    for idx, call in enumerate((recorded_posts[2], recorded_posts[3]), start=1):
        assert call["json"] is None
        fields = {name: val for name, val in call["files"]}
        assert "input_image_0" in fields
        assert fields["input_image_0"][0] == "character_sheet.png"
        assert fields["input_image_0"][1] == ref_file.read_bytes()
        assert fields["width"] == (None, "1024")
        assert fields["height"] == (None, "1024")
        assert fields["seed"] == (None, str(sb["shots"][idx]["seed"]))

    assert "CF_SUPER_SECRET_TOKEN_XYZ" not in runs_log.read_text(encoding="utf-8")


def test_keyframes_ref_candidates_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_ACCT")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "CF_SECRET_TOKEN")

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr("pipeline.stage_keyframes.REFS_DIR", tmp_path / "outputs" / "refs")
    monkeypatch.setattr("pipeline.stage_keyframes.KEYFRAMES_DIR", tmp_path / "outputs" / "keyframes")
    monkeypatch.setattr(
        "pipeline.stage_keyframes.RunLogger",
        lambda: RunLogger(log_path=tmp_path / "runs.jsonl"),
    )
    monkeypatch.setattr(
        "pipeline.stage_keyframes.requests.post",
        lambda *_a, **_kw: _json_image_response(_make_png_bytes()),
    )

    rc = keyframes_main([str(sb_path), "--ref-candidates", "4"])
    assert rc == 0

    refs_dir = tmp_path / "outputs" / "refs"
    assert (refs_dir / "character_sheet.png").is_file()
    candidate_files = sorted(refs_dir.glob("character_sheet_seed_*.png"))
    assert len(candidate_files) == 4


def test_keyframes_retry_on_429_and_503_and_never_logs_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "CF_NEVER_LOG_THIS_TOKEN_12345"
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_ACCT")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", secret_token)

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)
    sleep_delays: list[float] = []
    attempts = 0
    png_bytes = _make_png_bytes()

    def flaky_post(_url: str, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _error_response(429, f"Rate limited with {secret_token}")
        if attempts == 2:
            return _error_response(503, f"Upstream unavailable for {secret_token}")
        return _json_image_response(png_bytes)

    summary = run_keyframes_stage(
        sb_path,
        refs_dir=tmp_path / "refs",
        keyframes_dir=tmp_path / "keyframes",
        logger=logger,
        post_fn=flaky_post,
        sleep_fn=sleep_delays.append,
        base_delay=0.5,
    )
    assert attempts == 6  # 2 retries on ref + 1 success + 3 shots
    assert sleep_delays == [0.5, 1.0]
    assert all(k.output_path.is_file() for k in summary["keyframes"])

    # Also test error logging redaction when retries exhaust
    def always_fail(_url: str, **_kwargs):
        return _error_response(503, f"Persistent failure leaking {secret_token}")

    with pytest.raises(RuntimeError) as exc_info:
        run_keyframes_stage(
            sb_path,
            refs_dir=tmp_path / "refs_fail",
            keyframes_dir=tmp_path / "kf_fail",
            logger=logger,
            post_fn=always_fail,
            sleep_fn=lambda _: None,
            max_retries=1,
            base_delay=0.0,
        )
    assert secret_token not in str(exc_info.value)
    assert secret_token not in runs_log.read_text(encoding="utf-8")


def test_keyframes_cache_invalidation_only_on_changed_shot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_ACCT")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "CF_TOKEN_CACHE_TEST")

    sb = get_sample_storyboard()
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    refs_dir = tmp_path / "refs"
    kf_dir = tmp_path / "keyframes"
    runs_log = tmp_path / "runs.jsonl"
    logger = RunLogger(log_path=runs_log)

    call_urls: list[str] = []

    def mock_post(url: str, **_kwargs):
        call_urls.append(url)
        return _json_image_response(_make_png_bytes())

    # Run 1: ref + 3 shots generated
    res1 = run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=logger,
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )
    assert len(call_urls) == 4
    assert res1["reference_sheet"].cache_hit is False
    assert [k.cache_hit for k in res1["keyframes"]] == [False, False, False]

    # Run 2: unchanged -> all hit
    call_urls.clear()
    res2 = run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=logger,
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )
    assert call_urls == []
    assert res2["reference_sheet"].cache_hit is True
    assert [k.cache_hit for k in res2["keyframes"]] == [True, True, True]

    # Run 3: edit ONLY shot_02's image_prompt -> ONLY shot_02 misses
    sb["shots"][1]["image_prompt"] += " Soft warm rim lighting."
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")
    call_urls.clear()
    res3 = run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=logger,
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )
    assert len(call_urls) == 1
    assert res3["reference_sheet"].cache_hit is True
    assert [k.cache_hit for k in res3["keyframes"]] == [True, False, True]

    # Run 4: replace character_sheet.png bytes -> only use_reference=True shots (shot_02, shot_03) miss
    (refs_dir / "character_sheet.png").write_bytes(_make_png_bytes((255, 0, 0)))
    # Touch meta so ref itself stays a hit? Wait: ref's own file hash isn't in ref's inputs; ref stays cached,
    # while downstream shots using ref see new reference_image_sha256!
    call_urls.clear()
    res4 = run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=logger,
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )
    assert len(call_urls) == 2
    assert [k.cache_hit for k in res4["keyframes"]] == [True, False, False]


def test_compose_prompt_clean_framing_and_auto_ref_model_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    composed = compose_prompt("Portrait of Father.", "Warm 35mm film.")
    assert "1024x1024" not in composed
    assert "16:9" not in composed
    assert "9:16" not in composed
    assert "no split screen, no borders, no text" in composed

    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_ACCT")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "CF_TOKEN_9B_TEST")
    sb = get_sample_storyboard()
    for shot in sb["shots"]:
        shot["image_model"] = "@cf/black-forest-labs/flux-2-klein-9b"
    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    urls: list[str] = []

    def mock_post(url: str, **_kwargs):
        urls.append(url)
        return _json_image_response(_make_png_bytes())

    res = run_keyframes_stage(
        sb_path,
        refs_dir=tmp_path / "refs",
        keyframes_dir=tmp_path / "kf",
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )
    assert res["reference_sheet"].model == "@cf/black-forest-labs/flux-2-klein-9b"
    assert urls[0].endswith("/ai/run/@cf/black-forest-labs/flux-2-klein-9b")


def test_keyframes_matched_character_refs_and_character_bible_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "CF_ACCT")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "CF_TOKEN_MATCH_TEST")

    refs_dir = tmp_path / "outputs" / "refs"
    kf_dir = tmp_path / "outputs" / "keyframes"
    refs_dir.mkdir(parents=True, exist_ok=True)
    father_bytes = _make_png_bytes((20, 40, 180))
    mother_bytes = _make_png_bytes((180, 40, 120))
    (refs_dir / "user_ref_1.png").write_bytes(father_bytes)
    (refs_dir / "user_ref_2.png").write_bytes(mother_bytes)

    sb = get_sample_storyboard()
    father_desc = "Young Ethiopian man in early 20s, short black hair, thin mustache, dark-rimmed glasses"
    mother_desc = "Young Ethiopian woman in early 20s, middle-parted black hair, white netela shawl"
    sb["project"]["character_bible"] = f"Father: {father_desc} | Mother: {mother_desc}"
    sb["project"]["character_profiles"] = [
        {"key": "father", "label": "Father", "description": father_desc, "reference_image": "user_ref_1.png"},
        {"key": "mother", "label": "Mother", "description": mother_desc, "reference_image": "user_ref_2.png"},
    ]
    # Add 4th shot so we test: landscape, father-solo, mother-solo, both
    both_shot = copy.deepcopy(sb["shots"][2])
    both_shot["id"] = "shot_04"
    both_shot["seed"] = 4104
    both_shot["image_prompt"] = "Wide courtyard portrait of Father and Mother greeting elders at dusk."
    both_shot["use_reference"] = True
    both_shot["characters"] = ["father", "mother"]
    both_shot["reference_images"] = ["user_ref_1.png", "user_ref_2.png"]
    sb["shots"].append(both_shot)

    sb["shots"][0]["use_reference"] = False
    sb["shots"][0]["characters"] = []
    sb["shots"][1]["use_reference"] = True
    sb["shots"][1]["characters"] = ["father"]
    sb["shots"][1]["image_prompt"] = "Medium shot walking down a sunlit village lane."
    sb["shots"][2]["use_reference"] = True
    sb["shots"][2]["characters"] = ["mother"]
    sb["shots"][2]["image_prompt"] = "Medium shot sweeping a sunlit stone compound."

    sb_path = tmp_path / "storyboard.json"
    sb_path.write_text(json.dumps(sb, ensure_ascii=False), encoding="utf-8")

    recorded: list[dict[str, tuple]] = []

    def mock_post(_url: str, *, files=None, **_kwargs):
        if files is not None:
            recorded.append({name: val for name, val in files})
        return _json_image_response(_make_png_bytes())

    run_keyframes_stage(
        sb_path,
        refs_dir=refs_dir,
        keyframes_dir=kf_dir,
        logger=RunLogger(log_path=tmp_path / "runs.jsonl"),
        post_fn=mock_post,
        sleep_fn=lambda _: None,
    )

    # 1 character_sheet + 4 shots = 5 calls (zero extra calls for uploaded refs)
    assert len(recorded) == 5

    # shot_01 (landscape): no input_image_* and no character descriptions injected
    s1 = recorded[1]
    assert "input_image_0" not in s1
    assert father_desc not in s1["prompt"][1]
    assert "warm 35mm golden-hour Ethiopian highland village film still" in s1["prompt"][1]

    # shot_02 (father solo): ONLY user_ref_1.png and Father locked description verbatim
    s2 = recorded[2]
    assert s2["input_image_0"][0] == "user_ref_1.png"
    assert s2["input_image_0"][1] == father_bytes
    assert "input_image_1" not in s2
    assert father_desc in s2["prompt"][1]
    assert mother_desc not in s2["prompt"][1]

    # shot_03 (mother solo): ONLY user_ref_2.png and Mother locked description verbatim
    s3 = recorded[3]
    assert s3["input_image_0"][0] == "user_ref_2.png"
    assert s3["input_image_0"][1] == mother_bytes
    assert "input_image_1" not in s3
    assert mother_desc in s3["prompt"][1]
    assert father_desc not in s3["prompt"][1]

    # shot_04 (both): BOTH user_ref_1.png and user_ref_2.png + both locked descriptions
    s4 = recorded[4]
    assert s4["input_image_0"][0] == "user_ref_1.png"
    assert s4["input_image_1"][0] == "user_ref_2.png"
    assert father_desc in s4["prompt"][1]
    assert mother_desc in s4["prompt"][1]
