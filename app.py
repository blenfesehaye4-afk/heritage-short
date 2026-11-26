"""Heritage Short — Single-screen Streamlit studio for turning family memories into narrated films."""

from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable

from google import genai
from google.genai import types
from PIL import Image, ImageEnhance, ImageStat
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
import streamlit as st

from pipeline.cache import StageCache
from pipeline.config import (
    FINAL_DIR,
    KEYFRAMES_DIR,
    MUSIC_DIR,
    NARRATION_DIR,
    REFS_DIR,
    ROOT_DIR,
    RUNS_LOG_PATH,
    SHOTS_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
)
from pipeline.key_pool import (
    ApiKeyPool,
    QuotaExhaustedError,
    is_quota_error,
    is_transient_server_error,
)
from pipeline.logger import RunLogger
from pipeline.run_all import run_pipeline
from pipeline.stage_assemble import (
    END_CARD_DURATION_S,
    build_disclosure_line,
    build_mastered_audio,
    export_aspect_film,
    render_end_card_png,
)
from pipeline.stage_keyframes import DEFAULT_IMAGE_MODEL, GLOBAL_STYLE_SUFFIX, run_keyframes_stage
from pipeline.stage_music import find_selected_score, run_music_stage
from pipeline.stage_narration import (
    generate_silent_fallback_wav,
    measure_wav,
    run_narration_stage,
)
from pipeline.stage_radio_cut import write_srt_subtitles
from pipeline.stage_shots import (
    BREATH_PADDING_S,
    MOTION_DIRECTIONS,
    TARGET_FPS,
    _sha256_file_hex,
    get_video_duration_s,
)
from pipeline.validate import (
    StoryboardValidationError,
    load_schema,
    validate_storyboard_data,
)

REFERENCES_DIR: Path = ROOT_DIR / "outputs" / "references"
ALIGNED_KEYFRAMES_DIR: Path = REFERENCES_DIR / "aligned"

STORYBOARD_GEN_MODELS = ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")

LANGUAGE_MAP: dict[str, str] = {
    "English": "en",
    "Amharic (አማርኛ)": "am",
    "Tigrigna (ትግርኛ)": "ti",
}

REF_ROLE_OPTIONS: tuple[str, ...] = (
    "Auto (Match from story)",
    "Father",
    "Mother",
    "Grandfather",
    "Grandmother",
    "Brother / Sister",
    "Elder Relative",
    "Story Subject",
)

VOICE_TONE_MAP: dict[str, str] = {
    "Warm": "Aoede",
    "Calm": "Kore",
}


# ---------------------------------------------------------------------------
# Strict Pydantic Storyboard Contract (mirrors schema/storyboard.schema.json)
# ---------------------------------------------------------------------------
class CharacterProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str = Field(min_length=1)
    reference_image: str = ""


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    language: str = Field(min_length=1)
    target_aspect_ratios: list[str] = Field(min_length=1)
    style_block: str = Field(min_length=1)
    character_sheet_prompt: str = Field(min_length=1)
    narrator_voice: str = Field(min_length=1)
    narrator_style: str = Field(min_length=1)
    narrator_pacing: str = Field(min_length=1)
    end_card_text: str = Field(min_length=1)
    character_bible: str = ""
    character_profiles: list[CharacterProfile] = Field(default_factory=list)


class MusicConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caption: str = Field(min_length=1)
    bpm: float = Field(gt=0)
    key: str = Field(min_length=1)
    duration_s: float = Field(gt=0)
    instrumental: bool
    candidates_seeds: list[int] = Field(min_length=1)


class ShotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    reason: str = Field(min_length=1)
    duration_s: float = Field(gt=0)
    shot_type: str = Field(min_length=1)
    image_prompt: str = Field(min_length=1)
    motion_prompt: str = Field(min_length=1)
    seed: int = Field(ge=0)
    narration_text: str
    subtitle_en: str
    image_model: str = Field(default=DEFAULT_IMAGE_MODEL, min_length=1)
    use_reference: bool
    characters: list[str] = Field(default_factory=list)
    reference_images: list[str] = Field(default_factory=list)


class Storyboard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig
    music: MusicConfig
    shots: list[ShotConfig] = Field(min_length=3, max_length=15)

    @model_validator(mode="after")
    def _check_unique_shot_ids(self) -> "Storyboard":
        ids = [shot.id for shot in self.shots]
        if len(ids) != len(set(ids)):
            raise ValueError("Shot IDs must be unique.")
        return self


# ---------------------------------------------------------------------------
# Custom Dark-Cinema CSS
# ---------------------------------------------------------------------------
CINEMA_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stSidebar"] {display: none;}
header[data-testid="stHeader"] {display: none;}

.stApp {
    background-color: #111215;
    color: #F3EFEA;
    font-family: "Segoe UI Variable", "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
}

.stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp input, .stApp textarea, .stApp select {
    font-family: "Segoe UI Variable", "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 2.0rem;
    padding-bottom: 3.0rem;
    padding-left: 2.2rem;
    padding-right: 2.2rem;
    max-width: 1260px;
}

.cinema-header {
    padding-bottom: 1.15rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(212, 163, 89, 0.35);
}

.cinema-brand {
    font-family: "Segoe UI Variable", "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #F3EFEA;
    margin: 0;
    line-height: 1.12;
}

.cinema-brand span {
    color: #D4A359;
}

.cinema-tagline {
    font-size: 1.0rem;
    font-weight: 400;
    letter-spacing: 0.005em;
    color: #B4AFA6;
    margin-top: 0.4rem;
    margin-bottom: 0;
}

.card-heading {
    font-family: "Segoe UI Variable", "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 1.12rem;
    font-weight: 650;
    letter-spacing: -0.012em;
    color: #F3EFEA;
    margin-bottom: 0.22rem;
}

.card-sub {
    font-size: 0.85rem;
    color: #9E9990;
    margin-bottom: 0.9rem;
}

.render-warning-box {
    background: rgba(212, 163, 89, 0.10);
    border: 1px solid rgba(212, 163, 89, 0.45);
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    margin-top: 0.65rem;
    margin-bottom: 0.65rem;
    font-size: 0.86rem;
    line-height: 1.45;
    color: #F3EFEA;
}

.render-warning-eta {
    color: #F2C97D;
    font-weight: 700;
    margin-bottom: 0.25rem;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.lock-marker) {
    position: relative;
    pointer-events: none !important;
    user-select: none !important;
    opacity: 0.55;
}

div[data-testid="stVerticalBlockBorderWrapper"]:has(.lock-marker) * {
    pointer-events: none !important;
}

.locked-theater-box {
    background: linear-gradient(160deg, #16181E 0%, #111215 100%);
    border: 1px dashed rgba(212, 163, 89, 0.42);
    border-radius: 12px;
    padding: 4.5rem 1.5rem;
    text-align: center;
    margin: 0.5rem 0 1.0rem 0;
    pointer-events: none;
    user-select: none;
}

.empty-theater {
    background: linear-gradient(160deg, #16181E 0%, #111215 100%);
    border: 1px dashed rgba(212, 163, 89, 0.32);
    border-radius: 12px;
    padding: 4.5rem 1.5rem;
    text-align: center;
    margin: 0.5rem 0 1.0rem 0;
}

.empty-theater-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #F3EFEA;
    margin-bottom: 0.35rem;
}

.empty-theater-sub {
    font-size: 0.88rem;
    color: #9A958C;
}

.runtime-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-bottom: 0.65rem;
}

.runtime-badge-ok {
    background: rgba(110, 231, 183, 0.10);
    border: 1px solid rgba(110, 231, 183, 0.40);
    color: #6EE7B7;
}

.runtime-badge-warn {
    background: rgba(212, 163, 89, 0.12);
    border: 1px solid rgba(212, 163, 89, 0.45);
    color: #F2C97D;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #181A20;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 0.35rem;
}

div.stButton > button[kind="primary"] {
    font-family: "Segoe UI Variable", "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    letter-spacing: 0.01em;
    background-color: #D4A359;
    color: #111215;
    border: 1px solid #D4A359;
    font-weight: 700;
    border-radius: 10px;
    padding-top: 0.65rem;
    padding-bottom: 0.65rem;
    transition: all 0.16s ease;
}

div.stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: #E3B66E;
    border-color: #E3B66E;
    color: #111215;
    transform: translateY(-1px);
}

div.stButton > button[kind="primary"]:disabled {
    background-color: rgba(212, 163, 89, 0.25);
    border-color: rgba(212, 163, 89, 0.25);
    color: rgba(243, 239, 234, 0.45);
}

div[data-testid="stDownloadButton"] > button {
    border-radius: 10px;
    border: 1px solid rgba(212, 163, 89, 0.42);
    background-color: #1E2129;
    color: #F3EFEA;
    font-weight: 600;
}

div[data-testid="stDownloadButton"] > button:hover:not(:disabled) {
    border-color: #D4A359;
    color: #D4A359;
}
</style>
"""


# ---------------------------------------------------------------------------
# Storyboard Generation & Telemetry Helpers
# ---------------------------------------------------------------------------
_UNSUPPORTED_GEMINI_SCHEMA_KEYS = frozenset(
    {
        "$schema",
        "$id",
        "$comment",
        "uniqueItems",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "additionalProperties",
        "additional_properties",
    }
)


def _sanitize_schema_for_gemini(node: Any) -> Any:
    """Recursively normalize a JSON Schema dict for google-genai types.Schema."""
    if isinstance(node, list):
        return [_sanitize_schema_for_gemini(item) for item in node]
    if not isinstance(node, dict):
        return node

    cleaned: dict[str, Any] = {}
    for key, val in node.items():
        if key in _UNSUPPORTED_GEMINI_SCHEMA_KEYS:
            continue
        cleaned[key] = _sanitize_schema_for_gemini(val)

    if "exclusiveMinimum" in node and isinstance(node["exclusiveMinimum"], (int, float)):
        ex_min = node["exclusiveMinimum"]
        fallback_min = 0.1 if ex_min == 0 else ex_min
        if "minimum" not in cleaned:
            cleaned["minimum"] = fallback_min

    if "exclusiveMaximum" in node and isinstance(node["exclusiveMaximum"], (int, float)):
        if "maximum" not in cleaned:
            cleaned["maximum"] = node["exclusiveMaximum"]

    return cleaned


def _build_gemini_storyboard_schema() -> dict[str, Any]:
    """Load schema/storyboard.schema.json and sanitize it for Gemini response_schema."""
    raw = load_schema()
    sanitized = _sanitize_schema_for_gemini(raw)
    if isinstance(sanitized.get("properties"), dict) and isinstance(
        sanitized["properties"].get("shots"), dict
    ):
        sanitized["properties"]["shots"]["minItems"] = 8
        sanitized["properties"]["shots"]["maxItems"] = 10
    return sanitized


def _estimate_render_minutes(shot_count: int = 8) -> tuple[int, int]:
    """Estimate local CPU render time range in minutes from shot count."""
    low = max(2, round(shot_count * 0.375))
    high = max(low + 2, round(shot_count * 0.75))
    return low, high


def _normalize_storyboard_durations(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure shot durations sum into 64-78s (68-82s with end card) if outside 62-80s."""
    shots = payload.get("shots")
    if not isinstance(shots, list) or not shots:
        return payload

    raw_durs = [max(0.1, float(shot.get("duration_s", 7.5))) for shot in shots]
    total = sum(raw_durs)

    if total < 62.0 or total > 80.0:
        target_total = 71.0
        adjusted = list(raw_durs)
        for _ in range(12):
            cur_sum = sum(adjusted)
            if cur_sum <= 0:
                adjusted = [round(target_total / len(shots), 1)] * len(shots)
                break
            scale = target_total / cur_sum
            adjusted = [min(10.0, max(5.0, d * scale)) for d in adjusted]
            if 64.0 <= sum(adjusted) <= 78.0:
                break

        rounded = [round(d, 1) for d in adjusted]
        step_idx = 0
        while not (64.0 <= sum(rounded) <= 78.0) and step_idx < len(rounded) * 8:
            i = step_idx % len(rounded)
            cur = sum(rounded)
            if cur < 64.0 and rounded[i] < 10.0:
                delta = min(0.5, round(10.0 - rounded[i], 1), round(64.0 - cur, 1))
                if delta > 0:
                    rounded[i] = round(rounded[i] + delta, 1)
            elif cur > 78.0 and rounded[i] > 5.0:
                delta = min(0.5, round(rounded[i] - 5.0, 1), round(cur - 78.0, 1))
                if delta > 0:
                    rounded[i] = round(rounded[i] - delta, 1)
            step_idx += 1

        for shot, dur in zip(shots, rounded):
            shot["duration_s"] = dur

    final_shots_sum = sum(float(s["duration_s"]) for s in shots)
    music = payload.get("music")
    if isinstance(music, dict):
        music["duration_s"] = round(final_shots_sum + 4.0, 1)

    return payload


def save_user_reference_image(
    raw_bytes: bytes,
    output_path: Path | None = None,
) -> Path:
    """Normalize uploaded PNG/JPG bytes and save to outputs/refs/user_reference.png."""
    target = output_path or (REFS_DIR / "user_reference.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img.convert("RGB").save(target, format="PNG")
    return target


def save_user_reference_images(
    files: list[Any],
    refs_dir: Path | None = None,
    *,
    mirror_refs_dir: Path | None = None,
    seed_character_sheet: bool | None = None,
) -> list[Path]:
    """Save uploaded reference photos, sync to outputs/refs/, and seed character_sheet.png."""
    target_dir = refs_dir or REFS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    dirs_to_sync = [target_dir]
    if mirror_refs_dir is not None:
        mirror_refs_dir.mkdir(parents=True, exist_ok=True)
        if mirror_refs_dir.resolve() != target_dir.resolve():
            dirs_to_sync.append(mirror_refs_dir)

    saved: list[Path] = []
    for idx, uploaded in enumerate(files, start=1):
        raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else bytes(uploaded)
        out_path = target_dir / f"user_ref_{idx}.png"
        for sync_dir in dirs_to_sync:
            save_user_reference_image(raw, output_path=sync_dir / f"user_ref_{idx}.png")
        saved.append(out_path)

    for sync_dir in dirs_to_sync:
        for stale_path in sync_dir.glob("user_ref_*.png"):
            m = re.fullmatch(r"user_ref_(\d+)\.png", stale_path.name)
            if m and int(m.group(1)) > len(files):
                stale_path.unlink(missing_ok=True)

    should_seed = (mirror_refs_dir is not None) if seed_character_sheet is None else seed_character_sheet
    if should_seed and files:
        sheet_dir = mirror_refs_dir if mirror_refs_dir is not None else target_dir
        primary_bytes = files[0].getvalue() if hasattr(files[0], "getvalue") else bytes(files[0])
        char_sheet_path = sheet_dir / "character_sheet.png"
        save_user_reference_image(primary_bytes, output_path=char_sheet_path)
        ref_src = sheet_dir / "user_ref_1.png"
        ref_sha = _sha256_file_hex(ref_src)
        seed_hash = StageCache.compute_hash(
            stage="refs",
            shot_id="character_sheet",
            inputs={
                "seeded_from_user_ref": "user_ref_1.png",
                "reference_image_sha256": ref_sha,
            },
            file_deps=[ref_src],
        )
        StageCache().write_meta(
            stage="refs",
            shot_id="character_sheet",
            output_path=char_sheet_path,
            input_hash=seed_hash,
            extra={
                "model": "user_upload",
                "seed": 0,
                "seeded_from_user_ref": "user_ref_1.png",
                "reference_image_sha256": ref_sha,
            },
        )
    return saved


def extract_reference_style_note(
    image_path: Path,
    *,
    character_label: str | None = None,
    story_context: str | None = None,
    key_pool: ApiKeyPool | None = None,
    client_factory: Callable[[str], Any] | None = None,
    logger: RunLogger | None = None,
) -> str | None:
    """Use Gemini Vision to extract a concrete locked visual profile for a reference image."""
    if not image_path.is_file():
        return None

    run_logger = logger or RunLogger()
    try:
        pool = key_pool or ApiKeyPool(max_retries=0, sleep_fn=lambda _: None)
    except ValueError:
        return None

    make_client = client_factory or (lambda key: genai.Client(api_key=key))
    png_bytes = image_path.read_bytes()
    role_clause = (
        f"Subject role in the story: {character_label.strip()}. "
        if character_label and not character_label.startswith("Auto")
        else ""
    )
    story_clause = (
        f"Adapt apparent age stage cleanly to fit this story context: {story_context.strip()[:260]}. "
        if story_context and story_context.strip()
        else ""
    )
    vision_prompt = (
        "Analyze this single reference image for consistent animated film character design in 2-3 concise sentences. "
        f"{role_clause}{story_clause}"
        "Extract concrete visual attributes: apparent age stage, skin tone, face shape, hair length/style/parting, "
        "eyewear (glasses shape/rims or none), facial hair (mustache/beard or clean-shaven), clothing/shawl/fabric colors, "
        "and lighting/color palette. Do NOT guess any real person's personal name."
    )

    t0 = time.perf_counter()
    for idx, model_name in enumerate(STORYBOARD_GEN_MODELS):
        try:
            def _call(api_key: str, m: str = model_name) -> str:
                client = make_client(api_key)
                resp = client.models.generate_content(
                    model=m,
                    contents=[
                        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                        vision_prompt,
                    ],
                )
                return (getattr(resp, "text", None) or "").strip()

            note, key_slot = pool.execute(_call)
            if not note:
                raise RuntimeError(f"Empty vision response from {model_name}.")

            run_logger.log(
                stage="ref_vision",
                shot_id="user_reference",
                model=model_name,
                params={"chars": len(note)},
                latency_s=time.perf_counter() - t0,
                key_slot=key_slot,
                cache_hit=False,
                status="ok",
            )
            return note
        except Exception as exc:  # noqa: BLE001
            retryable = (
                isinstance(exc, QuotaExhaustedError)
                or is_quota_error(exc)
                or is_transient_server_error(exc)
            )
            if retryable and idx < len(STORYBOARD_GEN_MODELS) - 1:
                continue
            run_logger.log(
                stage="ref_vision",
                shot_id="user_reference",
                model=model_name,
                params={"fallback": "default_text_character_sheet"},
                latency_s=time.perf_counter() - t0,
                cache_hit=False,
                status="error",
                error=pool.redact(str(exc)),
            )
            return None

    return None


def analyze_reference_palette_local(image_path: Path) -> str:
    """Compute a fast, non-blocking local Pillow tone/color summary for reference conditioning."""
    if not image_path.is_file():
        return ""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        stat = ImageStat.Stat(rgb)
        r_mean, g_mean, b_mean = stat.mean[:3]
    luma = 0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean
    tone = (
        "warm golden-amber tones"
        if r_mean >= b_mean + 8
        else ("cool twilight blue tones" if b_mean >= r_mean + 8 else "balanced earthy neutral tones")
    )
    lighting = (
        "soft bright daylight"
        if luma >= 145
        else ("intimate warm low-key shadows" if luma <= 95 else "natural golden-hour contrast")
    )
    return f"Visual look aligned to uploaded reference palette: {tone}, {lighting}."


def _build_channel_transfer_lut(
    src_mean: float,
    src_std: float,
    ref_mean: float,
    ref_std: float,
) -> list[int]:
    scale = (ref_std / max(src_std, 12.0)) if src_std > 1e-3 else 1.0
    scale = max(0.75, min(1.30, 0.45 + 0.55 * scale))
    lut: list[int] = []
    for val in range(256):
        mapped = (val - src_mean) * scale + ref_mean
        lut.append(max(0, min(255, int(round(mapped)))))
    return lut


def align_keyframe_to_reference(
    keyframe_path: Path,
    reference_path: Path,
    output_path: Path,
    *,
    strength: float = 0.45,
) -> Path:
    """Blend a keyframe's color tone and visual look toward a reference image using Pillow."""
    alpha = max(0.0, min(1.0, float(strength)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(keyframe_path) as kf_img:
        src_rgb = kf_img.convert("RGB")
        if alpha <= 0.0 or not reference_path.is_file():
            src_rgb.save(output_path, format="PNG")
            return output_path

        with Image.open(reference_path) as ref_img:
            ref_rgb = ref_img.convert("RGB")
            src_stat = ImageStat.Stat(src_rgb)
            ref_stat = ImageStat.Stat(ref_rgb)

        r, g, b = src_rgb.split()
        r_lut = _build_channel_transfer_lut(src_stat.mean[0], src_stat.stddev[0], ref_stat.mean[0], ref_stat.stddev[0])
        g_lut = _build_channel_transfer_lut(src_stat.mean[1], src_stat.stddev[1], ref_stat.mean[1], ref_stat.stddev[1])
        b_lut = _build_channel_transfer_lut(src_stat.mean[2], src_stat.stddev[2], ref_stat.mean[2], ref_stat.stddev[2])
        transferred = Image.merge("RGB", (r.point(r_lut), g.point(g_lut), b.point(b_lut)))
        transferred = ImageEnhance.Color(transferred).enhance(1.04)
        blended = Image.blend(src_rgb, transferred, alpha)
        blended.save(output_path, format="PNG")
    return output_path


def backup_storyboard(storyboard_path: Path = STORYBOARD_PATH) -> Path | None:
    """Create a timestamped backup copy of storyboard.json before modifying it."""
    if not storyboard_path.is_file():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = storyboard_path.parent / f"storyboard.bak.{ts}.json"
    counter = 1
    while backup_path.exists():
        backup_path = storyboard_path.parent / f"storyboard.bak.{ts}_{counter}.json"
        counter += 1
    shutil.copy2(storyboard_path, backup_path)
    return backup_path


def archive_stale_keyframes(keyframes_dir: Path = KEYFRAMES_DIR) -> Path | None:
    """Move previous story shot_*.png (and sidecar .meta*) into _prev_<timestamp>/ before regenerating."""
    if not keyframes_dir.is_dir():
        return None
    candidates: list[Path] = []
    for pattern in ("shot_*.png", "shot_*.meta", "shot_*.meta.json"):
        candidates.extend(sorted(keyframes_dir.glob(pattern)))
    if not candidates:
        return None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = keyframes_dir / f"_prev_{stamp}"
    suffix = 1
    while archive_dir.exists():
        archive_dir = keyframes_dir / f"_prev_{stamp}_{suffix}"
        suffix += 1
    archive_dir.mkdir(parents=True, exist_ok=True)

    for item in candidates:
        if item.is_file():
            shutil.move(str(item), str(archive_dir / item.name))
    return archive_dir


def clear_stale_video_renders(
    *,
    shots_dir: Path = SHOTS_DIR,
    final_dir: Path = FINAL_DIR,
) -> list[Path]:
    """Delete stale shot/final MP4 renders while preserving narration WAVs, keyframes PNGs, and music."""
    removed: list[Path] = []
    if shots_dir.is_dir():
        for pattern in ("*.mp4", "*.mp4.meta.json"):
            for item in shots_dir.glob(pattern):
                item.unlink(missing_ok=True)
                removed.append(item)
    if final_dir.is_dir():
        for item in final_dir.glob("*.mp4"):
            item.unlink(missing_ok=True)
            removed.append(item)
    return removed


def _split_text_into_beats(memory_text: str, target_count: int = 8) -> list[str]:
    """Split a narrative string cleanly into sequential beats."""
    clean = " ".join((memory_text or "").strip().split())
    if not clean:
        return ["A quiet family moment remembered across generations."] * target_count

    raw_sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?።])\s+|\n+", clean)
        if s and s.strip()
    ]
    if not raw_sentences:
        raw_sentences = [clean]

    beats: list[str] = []
    for sent in raw_sentences:
        if len(raw_sentences) < target_count and any(sep in sent for sep in (";", "—", ",", "፣")):
            parts = [p.strip() for p in re.split(r"[;—]+|,\s+|፣\s*", sent) if p.strip()]
            beats.extend(parts)
        else:
            beats.append(sent)

    while len(beats) < target_count:
        idx = max(range(len(beats)), key=lambda i: len(beats[i].split()))
        words = beats[idx].split()
        if len(words) < 6:
            break
        mid = len(words) // 2
        beats = beats[:idx] + [" ".join(words[:mid]), " ".join(words[mid:])] + beats[idx + 1 :]

    while len(beats) < target_count:
        beats.append(beats[-1])

    if len(beats) > target_count:
        merged: list[str] = []
        chunk = len(beats) / float(target_count)
        for i in range(target_count):
            start = int(round(i * chunk))
            end = int(round((i + 1) * chunk)) if i < target_count - 1 else len(beats)
            slice_txt = " ".join(beats[start:end]).strip()
            merged.append(slice_txt or beats[min(start, len(beats) - 1)])
        beats = merged

    return beats[:target_count]


def split_narrative_into_shots(
    memory_text: str,
    *,
    base_storyboard: dict[str, Any] | None = None,
    language_code: str = "am",
    voice_name: str = "Aoede",
    voice_tone: str = "Warm",
    reference_style_note: str | None = None,
    reference_profiles: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Deterministically convert a narrative into a valid 8-10 shot storyboard without API blocking."""
    seed_sb: dict[str, Any] = {}
    if isinstance(base_storyboard, dict):
        seed_sb = json.loads(json.dumps(base_storyboard))

    existing_shots = seed_sb.get("shots") if isinstance(seed_sb.get("shots"), list) else []
    n_shots = len(existing_shots) if 8 <= len(existing_shots) <= 10 else 8
    beats = _split_text_into_beats(memory_text, target_count=n_shots)

    narrator_style = (
        "Warm, intimate oral family storyteller with gentle emotional resonance."
        if voice_tone == "Warm"
        else "Calm, reflective, soothing storyteller with serene studio presence."
    )
    base_proj = seed_sb.get("project") if isinstance(seed_sb.get("project"), dict) else {}
    char_sheet = str(
        base_proj.get("character_sheet_prompt")
        or "Single-subject studio character sheet in warm Ethiopian highland village cinema lighting, natural skin tones, no text, no borders."
    ).strip()
    if reference_style_note and reference_style_note.strip() and reference_style_note.strip() not in char_sheet:
        char_sheet = f"{char_sheet} {reference_style_note.strip()}".strip()

    seed_offset = int.from_bytes(
        hashlib.sha256((memory_text or "").encode("utf-8")).digest()[:2],
        "big",
    ) % 1000
    seed_base = 6101 + seed_offset

    framings = ("Wide shot", "Medium shot", "Medium close-up", "Close-up")
    motion_prompts = (
        "Slow gentle push-in across warm golden-hour sunlight.",
        "Subtle steady pan following natural posture and light.",
        "Calm intimate push-in as fine sunlit dust drifts gently.",
        "Slow pull-back revealing the surrounding highland courtyard.",
    )

    has_uploaded_refs = bool(reference_profiles)
    shots_out: list[dict[str, Any]] = []
    for idx, beat in enumerate(beats):
        prev = existing_shots[idx] if idx < len(existing_shots) and isinstance(existing_shots[idx], dict) else {}
        shot_id = f"shot_{idx + 1:02d}"
        dur_s = float(prev.get("duration_s") or 8.5)
        framing = framings[idx % len(framings)]
        clean_beat = beat.strip()
        shots_out.append(
            {
                "id": shot_id,
                "reason": f"Visualize narrative beat {idx + 1}: {clean_beat[:120]}",
                "duration_s": max(5.0, min(10.0, dur_s)),
                "shot_type": framing.lower().replace(" ", "_"),
                "image_prompt": (
                    f"{framing} depicting {clean_beat} in an Ethiopian highland village setting, {GLOBAL_STYLE_SUFFIX}."
                ),
                "motion_prompt": motion_prompts[idx % len(motion_prompts)],
                "seed": seed_base + idx,
                "narration_text": clean_beat,
                "subtitle_en": clean_beat,
                "image_model": DEFAULT_IMAGE_MODEL,
                "use_reference": has_uploaded_refs,
                "characters": [],
                "reference_images": [],
            }
        )

    base_music = seed_sb.get("music") if isinstance(seed_sb.get("music"), dict) else {}
    total_dur = round(sum(s["duration_s"] for s in shots_out) + 4.0, 1)
    title_words = [w.strip(".,!?;:\"'-") for w in (memory_text or "").split() if w.strip()]
    derived_title = " ".join(title_words[:6]).strip()
    story_title = (
        str(base_proj.get("title") or "").strip()
        or (f"{derived_title}..." if len(title_words) > 6 else derived_title)
        or "Family Memory Short"
    )
    payload: dict[str, Any] = {
        "project": {
            "title": story_title,
            "language": language_code,
            "target_aspect_ratios": ["16:9", "9:16"],
            "style_block": f"{GLOBAL_STYLE_SUFFIX}, zero text, zero borders.",
            "character_sheet_prompt": char_sheet,
            "narrator_voice": voice_name,
            "narrator_style": narrator_style,
            "narrator_pacing": str(base_proj.get("narrator_pacing") or "Measured, unhurried, leaving gentle pauses between phrases."),
            "end_card_text": str(base_proj.get("end_card_text") or "A cherished family memory kept alive."),
            "character_bible": "",
            "character_profiles": [],
        },
        "music": {
            "caption": str(base_music.get("caption") or "Gentle acoustic Ethiopian krar pentatonic melody with warm strings, tender and nostalgic."),
            "bpm": float(base_music.get("bpm") or 72),
            "key": str(base_music.get("key") or "D major"),
            "duration_s": total_dur,
            "instrumental": bool(base_music.get("instrumental", True)),
            "candidates_seeds": list(base_music.get("candidates_seeds") or [1401, 2802, 4203]),
        },
        "shots": shots_out,
    }
    payload = _reconcile_storyboard_characters(
        payload,
        reference_profiles=reference_profiles,
        reference_style_note=reference_style_note,
    )
    payload = _normalize_storyboard_durations(payload)
    model_obj = Storyboard.model_validate(payload)
    normalized = model_obj.model_dump()
    validate_storyboard_data(normalized)
    return normalized


def _norm_char_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_") or "character"


def _infer_shot_characters(
    shot: dict[str, Any],
    profiles: list[dict[str, str]],
) -> list[str]:
    """Infer character keys for a shot without ever blending multiple faces onto a solo shot."""
    valid_keys = {p["key"]: p for p in profiles}
    explicit = []
    for item in shot.get("characters") or []:
        k = _norm_char_key(str(item))
        if k in valid_keys and k not in explicit:
            explicit.append(k)
        else:
            # Also match by label
            for prof in profiles:
                if _norm_char_key(prof["label"]) == k and prof["key"] not in explicit:
                    explicit.append(prof["key"])
                    break
    if explicit:
        return explicit

    haystack = f"{shot.get('image_prompt', '')} {shot.get('reason', '')}".lower()
    inferred: list[str] = []
    role_aliases: dict[str, tuple[str, ...]] = {
        "father": ("father", "dad", "husband", "young man", "young ethiopian man", "groom"),
        "mother": ("mother", "mom", "wife", "young woman", "young ethiopian woman", "bride"),
        "grandfather": ("grandfather", "grandpa", "elderly man"),
        "grandmother": ("grandmother", "grandma", "elderly woman"),
    }
    for prof in profiles:
        pkey = prof["key"]
        aliases = (prof["label"].lower(), pkey.replace("_", " ")) + role_aliases.get(pkey, ())
        if any(re.search(rf"\b{re.escape(alias)}\b", haystack) for alias in aliases if alias):
            if pkey not in inferred:
                inferred.append(pkey)
    if inferred:
        return inferred
    if shot.get("use_reference") and len(profiles) == 1:
        return [profiles[0]["key"]]
    return []


def _reconcile_storyboard_characters(
    payload: dict[str, Any],
    *,
    reference_profiles: list[dict[str, str]] | None = None,
    reference_style_note: str | None = None,
) -> dict[str, Any]:
    """Deterministically enforce character_bible, character_profiles, and solo/group reference matching."""
    project = payload.setdefault("project", {})

    style_block = str(project.get("style_block") or "").strip()
    if GLOBAL_STYLE_SUFFIX.lower() not in style_block.lower():
        project["style_block"] = f"{style_block}, {GLOBAL_STYLE_SUFFIX}".strip(", ")

    profiles: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    for raw_prof in project.get("character_profiles") or []:
        if not isinstance(raw_prof, dict):
            continue
        label = str(raw_prof.get("label") or raw_prof.get("key") or "Subject").strip()
        key = _norm_char_key(str(raw_prof.get("key") or label))
        desc = str(raw_prof.get("description") or "").strip()
        ref_img = str(raw_prof.get("reference_image") or "").strip()
        if ref_img:
            ref_img = Path(ref_img).name
        if not desc or key in seen_keys:
            continue
        seen_keys.add(key)
        profiles.append(
            {
                "key": key,
                "label": label,
                "description": desc,
                "reference_image": ref_img,
            }
        )

    uploaded = [dict(r) for r in (reference_profiles or []) if r.get("filename")]
    if not uploaded:
        for prof in profiles:
            prof["reference_image"] = ""
    for ref_item in uploaded:
        fname = Path(str(ref_item["filename"])).name
        role_label = str(ref_item.get("role_label") or "").strip()
        vision_prof = str(ref_item.get("visual_profile") or "").strip()
        is_explicit_role = bool(role_label) and not role_label.startswith("Auto")

        target_prof: dict[str, str] | None = None
        if is_explicit_role:
            role_key = _norm_char_key(role_label)
            for prof in profiles:
                if prof["key"] == role_key or _norm_char_key(prof["label"]) == role_key:
                    target_prof = prof
                    break
            if target_prof is None:
                desc = vision_prof or str(project.get("character_sheet_prompt") or f"Locked portrait of {role_label}").strip()
                target_prof = {
                    "key": role_key,
                    "label": role_label,
                    "description": desc,
                    "reference_image": fname,
                }
                profiles.append(target_prof)
        else:
            for prof in profiles:
                if prof.get("reference_image") == fname:
                    target_prof = prof
                    break
            if target_prof is None and len(uploaded) == 1:
                if profiles:
                    target_prof = profiles[0]
                else:
                    fallback_desc = vision_prof or str(project.get("character_sheet_prompt") or "Main family protagonist").strip()
                    target_prof = {
                        "key": "subject",
                        "label": "Story Subject",
                        "description": fallback_desc,
                        "reference_image": fname,
                    }
                    profiles.append(target_prof)

        if target_prof is not None:
            target_prof["reference_image"] = fname
            if vision_prof and vision_prof not in target_prof["description"]:
                target_prof["description"] = f"{target_prof['description'].rstrip('. ')}. {vision_prof}".strip()

    if not profiles and str(project.get("character_sheet_prompt") or "").strip():
        base_desc = str(project["character_sheet_prompt"]).strip()
        if reference_style_note and reference_style_note.strip() and reference_style_note.strip() not in base_desc:
            base_desc = f"{base_desc} {reference_style_note.strip()}".strip()
        profiles.append(
            {
                "key": "protagonist",
                "label": "Main Subject",
                "description": base_desc,
                "reference_image": "",
            }
        )

    project["character_profiles"] = profiles
    if profiles:
        project["character_bible"] = " | ".join(
            f"{p['label']}: {p['description']}" for p in profiles
        )
    elif reference_style_note and reference_style_note.strip():
        project["character_bible"] = reference_style_note.strip()

    prof_by_key = {p["key"]: p for p in profiles}
    for shot in payload.get("shots", []):
        char_keys = _infer_shot_characters(shot, profiles)
        shot["characters"] = char_keys
        matched_refs: list[str] = []
        for ckey in char_keys:
            prof = prof_by_key.get(ckey)
            if not prof:
                continue
            ref_name = prof.get("reference_image", "").strip()
            if ref_name and ref_name not in matched_refs:
                matched_refs.append(ref_name)

        shot["reference_images"] = matched_refs
        if not char_keys:
            shot["use_reference"] = False
        else:
            # Ensure character shots stay anchored either via matched user_ref(s) or isolated character sheet
            shot["use_reference"] = bool(matched_refs or profiles)

    return payload


def _generate_family_storyboard(
    *,
    memory_text: str,
    language_code: str,
    voice_name: str,
    voice_tone: str,
    reference_style_note: str | None = None,
    reference_profiles: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Convert a 3-5 sentence family memory into an 8-10 shot storyboard via Gemini with fast local fallback."""
    backup_storyboard(STORYBOARD_PATH)
    run_logger = RunLogger()

    narrator_style = (
        "Warm, intimate oral family storyteller with gentle emotional resonance."
        if voice_tone == "Warm"
        else "Calm, reflective, soothing storyteller with serene studio presence."
    )

    try:
        pool = ApiKeyPool(max_retries=1, base_delay=0.5, max_delay=1.0)
    except ValueError:
        fallback_sb = split_narrative_into_shots(
            memory_text,
            language_code=language_code,
            voice_name=voice_name,
            voice_tone=voice_tone,
            reference_style_note=reference_style_note,
            reference_profiles=reference_profiles,
        )
        STORYBOARD_PATH.write_text(
            json.dumps(fallback_sb, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return fallback_sb

    if language_code == "am":
        lang_rule = (
            "Write `narration_text` in 100% pure Ethiopian Amharic (አማርኛ, Ge'ez script). "
            "Do NOT mix in Tigrigna, Oromo, or English words—use strictly authentic Amharic words, verbs, and grammar. "
            "Write `subtitle_en` as a faithful, concise English subtitle translation."
        )
    elif language_code == "ti":
        lang_rule = (
            "Write `narration_text` in 100% pure Tigrigna (ትግርኛ, Ge'ez script). "
            "Write 100% pure Tigrigna. Do NOT mix in Amharic words, verbs, or grammar "
            "(for example, use authentic Tigrigna verbs/particles like እዩ/እያ/ነይሩ/ኣሎ/ናይ instead of Amharic ነው/ነበር/አለ/ውስጥ). "
            "Write `subtitle_en` as a faithful, concise English subtitle translation."
        )
    else:
        lang_rule = (
            "Write `narration_text` in 100% pure, warm, poetic English without mixing in other languages, "
            "and `subtitle_en` matching the spoken English lines."
        )

    ref_lines: list[str] = []
    if reference_profiles:
        for idx, item in enumerate(reference_profiles, start=1):
            fname = item.get("filename") or f"user_ref_{idx}.png"
            role = item.get("role_label") or "Auto (Match from story)"
            vis = item.get("visual_profile") or "No Gemini Vision summary available; match role from story context."
            ref_lines.append(f"- File `{fname}` | User Label: `{role}` | Extracted Visual Profile: {vis}")
    elif reference_style_note and reference_style_note.strip():
        ref_lines.append(f"- Visual Reference Note: {reference_style_note.strip()}")

    ref_section = (
        "\nUploaded Reference Photo Profiles (lock these concrete attributes into matching `project.character_profiles` and bind `reference_image` to the matching filename ONLY):\n"
        + "\n".join(ref_lines)
        + "\n"
        if ref_lines
        else ""
    )

    prompt = f"""You are a sensitive documentary filmmaker turning a real family memory into a short illustrated narrated film.

Family Memory:
{memory_text.strip()}

Language Code: {language_code}
Narrator Voice: {voice_name}
Narrator Tone: {voice_tone}
{ref_section}
Strict Contract Requirements:
1. Create between 8 and 10 shots (minimum 8 shots, maximum 10 shots) with sequential IDs "shot_01", "shot_02", ...
2. LANGUAGE LOCK: {lang_rule}
3. Keep each shot's `narration_text` concise (1-2 short sentences, ~10-15 words) so TTS audio fits cleanly inside each shot without stretching total runtime past 90 seconds.
4. Set individual shot `duration_s` values (typically 6-9 seconds each) so the sum across all shots falls between 64 and 78 seconds (producing a 68-82s total film including the ~4s closing end card).
5. `target_aspect_ratios` MUST be ["16:9", "9:16"].
6. Every shot MUST set `image_model` to "{DEFAULT_IMAGE_MODEL}", have a unique non-negative integer `seed`, and a gentle camera `motion_prompt`.
7. CHARACTER BIBLE & MATCHED REFERENCES:
   - Populate `project.character_profiles` with one object per recurring character (`key` like "father", "mother"; `label`; concrete `description` locking skin tone, story-adapted age, face shape, hair, eyewear/glasses or mustache/facial hair, clothing colors/fabrics; and `reference_image` set to the exact uploaded filename ONLY if a matching photo was provided above, otherwise `""`).
   - Populate `project.character_bible` as one unified locked summary of all character profiles.
   - Craft `project.character_sheet_prompt` for the primary protagonist portrait and set `project.style_block` to: "{GLOBAL_STYLE_SUFFIX}, zero text, zero borders".
   - For EVERY shot, populate `characters` with ONLY the key(s) present in that frame (e.g., `["father"]`, `["mother"]`, `["father", "mother"]`, or `[]` for scenery-only shots), and set `reference_images` to ONLY those present characters' `reference_image` filenames (NEVER include Father's photo on a Mother-only shot or vice versa).
   - Set `use_reference=true` when a shot includes character(s) and `use_reference=false` on pure landscape/scenery/object shots.
8. LITERAL SHOT VISUALS & CONTINUITY (CRITICAL):
   - Every shot's `image_prompt` MUST be 100% literal, directly depict its `narration_text`, and follow this exact structure:
     `[Camera framing: wide / medium / close-up] of [exact locked character description] doing [one single concrete physical action matching the narration line] in [specific Ethiopian highland village setting], {GLOBAL_STYLE_SUFFIX}.`
   - NEVER use abstract metaphors or unfilmable words inside `image_prompt` (for example: do NOT write "weight of duty", "destiny", "fate", "time passing", "hope", or "dreams"). Describe ONLY what a camera lens can physically see: posture, facial expression, hands, props, clothing, architecture, light.
   - Maintain strict shot-to-shot continuity: keep the same Ethiopian highland village details, exact same clothing and physical traits from `character_profiles`, and consistent golden-hour sunlight across adjacent scenes unless the story explicitly changes time or place.
9. Include a cohesive `music` block (`caption`, `bpm`, `key`, `duration_s` matching total shot duration + 4s, `instrumental=true`, and 3 `candidates_seeds`).
"""

    t0 = time.perf_counter()
    used_model = STORYBOARD_GEN_MODELS[0]
    gemini_response_schema = _build_gemini_storyboard_schema()
    bounded_models = STORYBOARD_GEN_MODELS[:2]

    for idx, model_name in enumerate(bounded_models):
        used_model = model_name
        try:
            def _call(api_key: str, m: str = model_name) -> dict[str, Any]:
                client = genai.Client(api_key=api_key)
                resp = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=gemini_response_schema,
                    ),
                )
                raw = (getattr(resp, "text", None) or "").strip()
                if not raw:
                    raise RuntimeError(f"Empty JSON response from {m}.")
                return json.loads(raw)

            payload, key_slot = pool.execute(_call)
            if isinstance(payload, dict) and isinstance(payload.get("project"), dict):
                payload["project"]["language"] = language_code
                payload["project"]["narrator_voice"] = voice_name
                payload["project"]["narrator_style"] = narrator_style
                payload["project"]["target_aspect_ratios"] = ["16:9", "9:16"]
                if reference_style_note and reference_style_note.strip():
                    base_char = str(payload["project"].get("character_sheet_prompt", "")).strip()
                    note_clean = reference_style_note.strip()
                    if note_clean not in base_char:
                        payload["project"]["character_sheet_prompt"] = (
                            f"{base_char} {note_clean}".strip()
                        )
            for shot in payload.get("shots", []):
                if not shot.get("image_model"):
                    shot["image_model"] = DEFAULT_IMAGE_MODEL

            shot_len = len(payload.get("shots", []))
            if not (8 <= shot_len <= 10):
                raise ValueError(
                    f"Expected 8-10 shots from Gemini, received {shot_len} shots."
                )

            payload = _reconcile_storyboard_characters(
                payload,
                reference_profiles=reference_profiles,
                reference_style_note=reference_style_note,
            )
            payload = _normalize_storyboard_durations(payload)
            model_obj = Storyboard.model_validate(payload)
            normalized = model_obj.model_dump()
            validate_storyboard_data(normalized)

            STORYBOARD_PATH.write_text(
                json.dumps(normalized, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            run_logger.log(
                stage="storyboard_gen",
                shot_id="__all__",
                model=used_model,
                params={"language": language_code, "voice": voice_name, "shots": shot_len},
                latency_s=time.perf_counter() - t0,
                key_slot=key_slot,
                cache_hit=False,
                status="ok",
            )
            return normalized
        except Exception as exc:  # noqa: BLE001
            retryable = (
                isinstance(exc, QuotaExhaustedError)
                or is_quota_error(exc)
                or is_transient_server_error(exc)
            )
            if retryable and idx < len(bounded_models) - 1:
                continue

            run_logger.log(
                stage="storyboard_gen",
                shot_id="__all__",
                model=used_model,
                params={"language": language_code, "voice": voice_name, "fallback": "local_split"},
                latency_s=time.perf_counter() - t0,
                cache_hit=False,
                status="error",
                error=pool.redact(str(exc)),
            )
            break

    fallback_sb = split_narrative_into_shots(
        memory_text,
        language_code=language_code,
        voice_name=voice_name,
        voice_tone=voice_tone,
        reference_style_note=reference_style_note,
        reference_profiles=reference_profiles,
    )
    STORYBOARD_PATH.write_text(
        json.dumps(fallback_sb, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return fallback_sb


def _read_latest_logs(limit: int = 8) -> str:
    if not RUNS_LOG_PATH.is_file():
        return "No runs logged yet."
    lines = [ln.strip() for ln in RUNS_LOG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return "No runs logged yet."
    return "\n".join(lines[-limit:])


def _ethics_notice_text() -> str:
    """Return a concise, generic consent & AI disclosure notice for end users."""
    return (
        "- **Permission:** Only depict or name living people if you have their consent "
        "(or a guardian's consent for minors).\n"
        "- **Voice & Likeness:** Narration uses standard prebuilt AI voices (no voice cloning), "
        "and visuals are stylized illustrations.\n"
        "- **AI Disclosure:** Every exported film includes a 3-second closing end card "
        "crediting the AI tools used."
    )


def _format_user_error(exc: BaseException) -> str:
    msg = str(exc)
    lower = msg.lower()
    if isinstance(exc, QuotaExhaustedError) or "429" in msg or "resource_exhausted" in lower or "quota" in lower:
        return (
            "API rate limit reached (HTTP 429 / quota exhausted). "
            "Any completed shots remain cached on disk—please wait a moment or add another key to `GEMINI_API_KEYS`, then click **Create My Family Film** again.\n\n"
            f"Details: {msg}"
        )
    if isinstance(exc, (ValidationError, StoryboardValidationError)):
        return (
            "The generated storyboard did not match the strict `storyboard.schema.json` contract. "
            f"Please try again.\n\nDetails: {msg}"
        )
    return f"Film creation paused due to an error: {msg}"


def _trigger_render() -> None:
    """Button callback setting explicit rendering state before the script body runs."""
    st.session_state["is_rendering"] = True
    st.session_state["pending_render"] = True
    st.session_state["pending_local_reassemble"] = False
    st.session_state["last_render_success"] = None
    st.session_state["last_render_error"] = None
    st.session_state["keyframes_notice"] = None
    st.session_state["kaggle_notice"] = None
    st.session_state["kaggle_reason_code"] = None
    st.session_state["kaggle_raw_detail"] = None


def _trigger_local_reassemble() -> None:
    """Button callback triggering local 9:16 + 16:9 re-assembly without Gemini API calls."""
    st.session_state["is_rendering"] = True
    st.session_state["pending_render"] = False
    st.session_state["pending_local_reassemble"] = True
    st.session_state["last_render_success"] = None
    st.session_state["last_render_error"] = None
    st.session_state["keyframes_notice"] = None
    st.session_state["kaggle_notice"] = None
    st.session_state["kaggle_reason_code"] = None
    st.session_state["kaggle_raw_detail"] = None


def _run_film_pipeline(
    storyboard_path: Path,
    *,
    status_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Run the 5-stage pipeline using automatic Kaggle Wan 2.2 → Local FFmpeg fallback."""
    return run_pipeline(storyboard_path, status_callback=status_callback)


def _is_retryable_external_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(tok in msg for tok in ("401", "403", "unauthorized", "authentication", "invalid api key")):
        return False
    if isinstance(exc, (QuotaExhaustedError, TimeoutError, ConnectionError)):
        return True
    return (
        is_quota_error(exc)
        or is_transient_server_error(exc)
        or "503" in msg
        or "unavailable" in msg
        or "429" in msg
        or "timed out" in msg
        or "timeout" in msg
    )


def run_with_bounded_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 1,
    backoff_s: float = 0.5,
    fallback_fn: Callable[[BaseException], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute an external call with bounded short retries, falling back immediately on 401/503/429/timeout."""
    attempts = max(1, int(max_retries) + 1)
    last_exc: BaseException | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if not _is_retryable_external_error(exc) or attempt >= attempts - 1:
                if fallback_fn is not None:
                    return fallback_fn(exc)
                raise
            delay = max(0.0, float(backoff_s)) * (2**attempt)
            if delay > 0:
                sleep_fn(delay)
    if fallback_fn is not None and last_exc is not None:
        return fallback_fn(last_exc)
    assert last_exc is not None
    raise last_exc


def _resolve_existing_music_on_disk(music_dir: Path = MUSIC_DIR) -> Path | None:
    """Find an existing non-candidate score or fallback track in outputs/music/ without overwriting."""
    if not music_dir.is_dir():
        return None
    selected = find_selected_score(music_dir)
    if selected is not None and selected.is_file():
        return selected
    for name in ("fallback_score.wav", "placeholder_drone.wav"):
        cand = music_dir / name
        if cand.is_file():
            return cand
    for pattern in ("*.wav", "*.mp3", "*.m4a", "*.flac"):
        for cand in sorted(music_dir.glob(pattern)):
            if not cand.name.startswith("score_cand_"):
                return cand
    return None


def _render_ken_burns_clip_at_size(
    image_path: Path,
    output_path: Path,
    *,
    duration_s: float,
    motion_mode: str,
    width: int,
    height: int,
    fps: int = TARGET_FPS,
) -> Path:
    """Render a local 24fps FFmpeg Ken Burns MP4 directly at `width`x`height`."""
    total_frames = max(1, int(round(float(duration_s) * fps)))
    exact_dur = total_frames / float(fps)
    denom = max(1, total_frames - 1)
    src_w, src_h = width * 2, height * 2

    if motion_mode == "zoom_in":
        expr = f"z='1+0.12*min(on/{denom},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == "zoom_out":
        expr = f"z='1.12-0.12*min(on/{denom},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif motion_mode == "pan_left":
        expr = f"z='1.10':x='(iw-iw/zoom)*(1-min(on/{denom},1))':y='ih/2-(ih/zoom/2)'"
    else:
        expr = f"z='1.10':x='(iw-iw/zoom)*min(on/{denom},1)':y='ih/2-(ih/zoom/2)'"

    vf = (
        f"scale={src_w}:{src_h}:force_original_aspect_ratio=increase,"
        f"crop={src_w}:{src_h},"
        f"zoompan={expr}:d={total_frames}:s={width}x{height}:fps={fps},"
        "format=yuv420p"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(image_path),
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg Ken Burns render failed ({output_path.name}): {proc.stderr.strip()}")
    return output_path


def _narration_needs_refresh(
    storyboard: dict[str, Any],
    *,
    narration_dir: Path = NARRATION_DIR,
) -> bool:
    """Return True if any shot WAV is missing or storyboard narration/language differs from timings.json."""
    shots = storyboard.get("shots", [])
    for shot in shots:
        if not (narration_dir / f"{shot['id']}.wav").is_file():
            return True

    timings_path = narration_dir / "timings.json"
    if not timings_path.is_file():
        return True
    try:
        timings = json.loads(timings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True

    sb_lang = str(storyboard.get("project", {}).get("language") or "").strip().lower()
    t_lang = str(timings.get("language") or "").strip().lower()
    if sb_lang and t_lang and sb_lang != t_lang:
        return True

    t_shots = timings.get("shots") or []
    if len(t_shots) != len(shots):
        return True
    for sb_shot, t_shot in zip(shots, t_shots):
        if str(sb_shot.get("id") or "") != str(t_shot.get("shot_id") or ""):
            return True
        if str(sb_shot.get("narration_text") or "").strip() != str(t_shot.get("narration_text") or "").strip():
            return True
    return False


def render_local_film_fast(
    storyboard_path: Path = STORYBOARD_PATH,
    *,
    render_9x16: bool = True,
    render_16x9: bool = True,
    reference_image_path: Path | None = None,
    align_strength: float = 0.0,
    allow_narration_api: bool = True,
    regenerate_keyframes: bool = False,
    status_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Render neutral 1024x1024 Ken Burns shots and export BOTH 9:16 and 16:9 final MP4s locally."""
    def _emit(msg: str) -> None:
        if status_callback is not None:
            status_callback(msg)

    storyboard = validate_storyboard_data(
        json.loads(storyboard_path.read_text(encoding="utf-8"))
    )
    clear_stale_video_renders(shots_dir=SHOTS_DIR, final_dir=FINAL_DIR)
    ensure_output_dirs()
    run_logger = RunLogger()

    shots = storyboard["shots"]
    project = storyboard["project"]

    # 1) Reuse existing narration WAVs ONLY when they match storyboard.json; refresh if new narrative or missing.
    needs_narration = _narration_needs_refresh(storyboard, narration_dir=NARRATION_DIR)
    if needs_narration:
        if allow_narration_api:
            _emit("Refreshing narration WAVs to match storyboard lines (cached / bounded retries)...")
            run_with_bounded_retry(
                lambda: run_narration_stage(storyboard_path),
                max_retries=1,
                backoff_s=0.5,
                fallback_fn=lambda exc: _emit(
                    f"Narration API fallback ({type(exc).__name__}); generating local WAVs for missing shots."
                ),
            )
        for s in shots:
            wav_p = NARRATION_DIR / f"{s['id']}.wav"
            if not wav_p.is_file():
                wav_p.parent.mkdir(parents=True, exist_ok=True)
                wav_p.write_bytes(generate_silent_fallback_wav(float(s["duration_s"])))

    # 2) For a new story render, archive old keyframes before generating fresh FLUX.2 images;
    #    surface a clear warning if Cloudflare fails instead of silently pretending old images are new.
    keyframes_warning: str | None = None
    archive_dir: Path | None = None
    if regenerate_keyframes and allow_narration_api:
        archive_dir = archive_stale_keyframes(KEYFRAMES_DIR)
        if archive_dir is not None:
            _emit(f"Archived previous story keyframes to `{archive_dir.name}/` before generating new shots.")
        _emit("Generating character-consistent FLUX.2 keyframes (cached / bounded retries)...")

        def _on_keyframes_failure(exc: BaseException) -> None:
            nonlocal keyframes_warning
            msg = str(exc).lower()
            if any(tok in msg for tok in ("401", "unauthorized", "authentication")) or "cloudflare" in msg:
                reason = "Cloudflare Workers AI credentials are missing or returned HTTP 401"
            elif "429" in msg or "quota" in msg or "rate" in msg:
                reason = "Cloudflare Workers AI quota/rate limit (HTTP 429) was reached"
            elif "503" in msg or "unavailable" in msg:
                reason = "Cloudflare Workers AI is temporarily unavailable (HTTP 503)"
            else:
                reason = f"{type(exc).__name__}: {exc}"
            keyframes_warning = (
                f"Fresh FLUX keyframes could not be generated ({reason}). "
                "Using reference/placeholder visuals rather than fresh story keyframes—update "
                "`CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env` to generate new FLUX images."
            )
            _emit(f"Warning: {keyframes_warning}")

        run_with_bounded_retry(
            lambda: run_keyframes_stage(storyboard_path),
            max_retries=1,
            backoff_s=0.5,
            fallback_fn=_on_keyframes_failure,
        )

    # 3) Resolve keyframes for each shot; never silently reuse old story shots when fresh generation failed.
    existing_kfs = sorted(KEYFRAMES_DIR.glob("shot_*.png"))
    shot_images: dict[str, Path] = {}
    for idx, s in enumerate(shots):
        sid = s["id"]
        src_kf = KEYFRAMES_DIR / f"{sid}.png"
        if not src_kf.is_file():
            if existing_kfs:
                src_kf = existing_kfs[idx % len(existing_kfs)]
            elif reference_image_path is not None and reference_image_path.is_file():
                src_kf = reference_image_path
            elif archive_dir is None:
                src_kf = ALIGNED_KEYFRAMES_DIR / f"{sid}_fallback.png"
                src_kf.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (1024, 1024), color=(72, 54, 40)).save(src_kf, format="PNG")
            else:
                # Fresh keyframe generation failed without a user ref: render neutral warm scene card
                src_kf = ALIGNED_KEYFRAMES_DIR / f"{sid}_fallback.png"
                src_kf.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (1024, 1024), color=(44, 38, 34)).save(src_kf, format="PNG")

        if reference_image_path is not None and reference_image_path.is_file() and align_strength > 0:
            aligned_p = ALIGNED_KEYFRAMES_DIR / f"{sid}.png"
            align_keyframe_to_reference(
                src_kf,
                reference_image_path,
                aligned_p,
                strength=align_strength,
            )
            shot_images[sid] = aligned_p
        else:
            shot_images[sid] = src_kf

    if reference_image_path is not None and reference_image_path.is_file() and align_strength > 0:
        _emit(
            f"Aligned {len(shot_images)} keyframe(s) visually toward `{reference_image_path.name}` "
            f"(strength={align_strength:.2f}, originals in `outputs/keyframes/` preserved)."
        )

    # 3) Reuse existing outputs/music/* cleanly (no API calls if already present on disk).
    music_wav = _resolve_existing_music_on_disk(MUSIC_DIR)
    if music_wav is None:
        _emit("Resolving music score...")
        run_with_bounded_retry(
            lambda: run_music_stage(storyboard_path, validate=False),
            max_retries=1,
            backoff_s=0.5,
            fallback_fn=lambda exc: _emit(
                f"Music fallback ({type(exc).__name__}); checking existing disk tracks."
            ),
        )
        music_wav = _resolve_existing_music_on_disk(MUSIC_DIR)
    if music_wav is None:
        from pipeline.stage_music import FALLBACK_FILENAME, generate_fallback_score

        total_est = sum(float(s["duration_s"]) for s in shots) + 4.0
        music_wav = generate_fallback_score(MUSIC_DIR / FALLBACK_FILENAME, duration_s=total_est)

    # 4) Render neutral 1024x1024 (24 fps) FFmpeg Ken Burns shots so 9:16 & 16:9 crop cleanly.
    _emit(f"Rendering {len(shots)} local FFmpeg Ken Burns shot clip(s) at 1024x1024 (24 fps)...")

    stage_cache = StageCache()
    timeline: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    cursor_s = 0.0
    for idx, shot in enumerate(shots):
        sid = shot["id"]
        wav_p = NARRATION_DIR / f"{sid}.wav"
        narr_dur, _, _, _ = measure_wav(wav_p)
        target_dur = round(narr_dur + BREATH_PADDING_S, 4)
        kb_dir = MOTION_DIRECTIONS[idx % len(MOTION_DIRECTIONS)]
        shot_motion_mode = f"ken_burns_{kb_dir}"
        source_path = shot_images[sid]
        clip_p = SHOTS_DIR / f"{sid}.mp4"

        t_shot = time.perf_counter()
        _render_ken_burns_clip_at_size(
            source_path,
            clip_p,
            duration_s=target_dur,
            motion_mode=kb_dir,
            width=1024,
            height=1024,
        )
        clip_dur = get_video_duration_s(clip_p)
        cache_inputs = {
            "input_media_sha256": _sha256_file_hex(source_path),
            "target_duration_s": target_dur,
            "motion_mode": shot_motion_mode,
        }
        input_hash = stage_cache.compute_hash(
            stage="shots",
            shot_id=sid,
            inputs=cache_inputs,
            file_deps=[source_path],
        )
        stage_cache.write_meta(
            stage="shots",
            shot_id=sid,
            output_path=clip_p,
            input_hash=input_hash,
            extra={
                "motion_mode": shot_motion_mode,
                "motion_source": "ffmpeg_local",
                "source_path": source_path.as_posix(),
                "target_duration_s": target_dur,
            },
        )
        shot_latency_s = time.perf_counter() - t_shot
        run_logger.log(
            stage="shots",
            shot_id=sid,
            model="ffmpeg-zoompan",
            params={
                "motion_mode": shot_motion_mode,
                "target_duration_s": target_dur,
                "motion_source": "ffmpeg_local",
                "fallback_reason": "ffmpeg_only",
            },
            seed=int(shot["seed"]),
            latency_s=shot_latency_s,
            cache_hit=False,
            status="ok",
        )
        sub_end = min(cursor_s + clip_dur, cursor_s + narr_dur)
        timeline.append(
            {
                "shot_id": sid,
                "clip_path": clip_p,
                "wav_path": wav_p,
                "clip_duration_s": clip_dur,
                "narration_duration_s": narr_dur,
                "start_s": cursor_s,
                "end_s": sub_end,
                "narration_text": shot["narration_text"],
                "subtitle_en": shot["subtitle_en"],
            }
        )
        provenance_rows.append(
            {
                "shot_id": sid,
                "motion_source": "ffmpeg_local",
                "motion_mode": shot_motion_mode,
                "fallback_reason": "local_ffmpeg_fast",
            }
        )
        cursor_s += clip_dur

    t_asm = time.perf_counter()
    total_film_s = cursor_s + END_CARD_DURATION_S
    srt_path = FINAL_DIR / "subtitles.srt"
    write_srt_subtitles(timeline, srt_path)

    master_audio_wav = FINAL_DIR / "master_audio.wav"
    build_mastered_audio(
        timeline,
        music_wav=music_wav,
        output_wav=master_audio_wav,
        total_duration_s=total_film_s,
    )

    disclosure_line = build_disclosure_line(
        storyboard,
        shots_dir=SHOTS_DIR,
        music_wav=music_wav,
    )

    for stale_card in ("_end_card_1080x1920.png", "_end_card_1920x1080.png"):
        stale_p = FINAL_DIR / stale_card
        if stale_p.is_file():
            stale_p.unlink()

    targets_to_export: list[tuple[int, int, Path, str, int, int]] = []
    if render_9x16:
        targets_to_export.append((1080, 1920, FINAL_DIR / "film_9x16.mp4", "9x16", 26, 7))
    if render_16x9:
        targets_to_export.append((1920, 1080, FINAL_DIR / "film_16x9.mp4", "16x9", 18, 12))
    if not targets_to_export:
        targets_to_export = [
            (1080, 1920, FINAL_DIR / "film_9x16.mp4", "9x16", 26, 7),
            (1920, 1080, FINAL_DIR / "film_16x9.mp4", "16x9", 18, 12),
        ]

    exported_files: list[Path] = []
    for width, height, out_mp4, aspect_tag, margin_v, font_size in targets_to_export:
        end_png = FINAL_DIR / f"_end_card_{aspect_tag}.png"
        render_end_card_png(
            end_png,
            width=width,
            height=height,
            title=project["title"],
            end_card_text=project["end_card_text"],
            disclosure=disclosure_line,
        )
        _emit(f"Concatenating shots & muxing audio into `{out_mp4.name}` ({width}x{height})...")
        export_aspect_film(
            timeline,
            master_audio_wav=master_audio_wav,
            end_card_png=end_png,
            srt_path=srt_path,
            output_mp4=out_mp4,
            width=width,
            height=height,
            total_duration_s=total_film_s,
            margin_v=margin_v,
            font_size=font_size,
        )
        exported_files.append(out_mp4)

    asm_latency_s = time.perf_counter() - t_asm
    run_logger.log(
        stage="assemble",
        shot_id="__all__",
        model="ffmpeg",
        params={
            "total_duration_s": round(total_film_s, 3),
            "music": music_wav.name,
            "disclosure": disclosure_line,
            "exports": [p.name for p in exported_files],
        },
        latency_s=asm_latency_s,
        status="ok",
    )
    return {
        "exported": exported_files,
        "provenance": provenance_rows,
        "ffmpeg_count": len(shots),
        "wan22_count": 0,
        "total_duration_s": total_film_s,
        "keyframes_warning": keyframes_warning,
    }


def _humanize_fallback_reason(
    reason_code: str | None = None,
    *,
    fallback_notice: str | None = None,
    raw_detail: str | None = None,
) -> str:
    raw_lower = (raw_detail or "").lower()
    notice_lower = (fallback_notice or "").lower()

    if reason_code == "kaggle_gpu_quota_exhausted":
        return "Kaggle's 30-hour weekly GPU quota is finished"
    if (
        "missing kaggle api credentials" in raw_lower
        or "missing kaggle api credentials" in notice_lower
        or "not found on path" in raw_lower
        or "not configured" in notice_lower
    ):
        return "Kaggle API not configured"
    if reason_code == "kaggle_auth_error":
        return "Kaggle API authentication failed"
    if reason_code == "kaggle_timeout":
        return "Kaggle Wan 2.2 timed out"
    if reason_code == "kaggle_partial_output":
        return "Kaggle completed partial clips; remaining shots rendered locally"
    if reason_code == "ffmpeg_only":
        return "Local FFmpeg only"
    if fallback_notice and fallback_notice.strip():
        return fallback_notice.strip().rstrip(".")
    return "Kaggle GPU unavailable"


def _build_motion_result_banner(
    wan22_count: int,
    ffmpeg_count: int,
    reason_code: str | None = None,
    *,
    fallback_notice: str | None = None,
    raw_detail: str | None = None,
) -> tuple[str, str] | None:
    """Return (level, message) for the prominent Screening & Downloads motion-engine banner."""
    total = wan22_count + ffmpeg_count
    if total <= 0:
        return None
    if ffmpeg_count == 0:
        return ("success", "Motion Engine Used: Kaggle Wan 2.2 (AI Video — all shots)")

    fallback_reason = _humanize_fallback_reason(
        reason_code,
        fallback_notice=fallback_notice,
        raw_detail=raw_detail,
    )
    if wan22_count > 0:
        return (
            "info",
            f"Motion Engine Used: Kaggle Wan 2.2 ({wan22_count}/{total} shots) "
            f"+ Local FFmpeg Fallback ({ffmpeg_count}/{total} shots) — {fallback_reason}",
        )
    return (
        "warning",
        f"Motion Engine Used: Local FFmpeg Fallback ({ffmpeg_count}/{total} shots) — {fallback_reason}",
    )


def _format_motion_badge(
    wan22_count: int,
    ffmpeg_count: int,
    reason_code: str | None = None,
) -> str | None:
    total = wan22_count + ffmpeg_count
    if total <= 0:
        return None
    if ffmpeg_count == 0:
        return f"Motion: {wan22_count}/{total} Kaggle Wan 2.2"
    if wan22_count > 0:
        return f"Motion: {wan22_count}/{total} Wan 2.2 + {ffmpeg_count}/{total} FFmpeg Fallback"

    reason_labels = {
        "kaggle_gpu_quota_exhausted": "Kaggle GPU quota exhausted",
        "kaggle_auth_error": "Kaggle auth failed",
        "kaggle_timeout": "Kaggle timed out",
        "kaggle_runtime_error": "Kaggle error",
        "ffmpeg_only": "Local FFmpeg only",
    }
    label = reason_labels.get(reason_code or "", "FFmpeg fallback")
    return f"Motion: {ffmpeg_count}/{total} Local FFmpeg ({label})"


def _load_disk_shot_provenance() -> tuple[list[dict[str, Any]], int, int, str | None]:
    """Load per-shot motion provenance from outputs/shots/*.meta.json and runs.jsonl."""
    if not STORYBOARD_PATH.is_file():
        return [], 0, 0, None
    try:
        sb = json.loads(STORYBOARD_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], 0, 0, None

    latest_logs: dict[str, dict[str, Any]] = {}
    if RUNS_LOG_PATH.is_file():
        for raw in RUNS_LOG_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("stage") == "shots" and rec.get("shot_id"):
                latest_logs[str(rec["shot_id"])] = rec

    rows: list[dict[str, Any]] = []
    wan_count = 0
    ff_count = 0
    detected_reason: str | None = None

    for shot in sb.get("shots", []):
        sid = str(shot.get("id", ""))
        meta_path = SHOTS_DIR / f"{sid}.mp4.meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        extra = meta.get("extra", {})
        motion_mode = str(extra.get("motion_mode") or "")
        motion_source = str(
            extra.get("motion_source")
            or ("wan22" if motion_mode == "wan22_normalized" else "ffmpeg_fallback")
        )
        log_params = latest_logs.get(sid, {}).get("params", {})
        fb_reason = log_params.get("fallback_reason")
        if fb_reason and not detected_reason:
            detected_reason = str(fb_reason)
        if motion_source == "wan22":
            wan_count += 1
        else:
            ff_count += 1
        rows.append(
            {
                "shot_id": sid,
                "motion_source": motion_source,
                "motion_mode": motion_mode,
                "fallback_reason": fb_reason or "-",
            }
        )

    return rows, wan_count, ff_count, detected_reason


# ---------------------------------------------------------------------------
# Single-Screen Application
# ---------------------------------------------------------------------------
def _render_warning_html(shot_label: str, eta_low: int, eta_high: int) -> str:
    return f"""
    <div class="render-warning-box">
        <div class="render-warning-eta">
            Estimated time: ~{eta_low}–{eta_high} minutes for {shot_label} on local CPU
        </div>
        <div>
            Do not click this button again while rendering—clicking it will restart and regenerate the film.
            Only click again if you intentionally want to regenerate from scratch.
        </div>
    </div>
    """


def main() -> None:
    st.set_page_config(
        page_title="Heritage Short",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    ensure_output_dirs()
    st.markdown(CINEMA_CSS, unsafe_allow_html=True)

    if "is_rendering" not in st.session_state:
        st.session_state["is_rendering"] = False
    if "pending_render" not in st.session_state:
        st.session_state["pending_render"] = False

    is_rendering = bool(st.session_state.get("is_rendering", False))

    st.markdown(
        """
        <div class="cinema-header">
            <h1 class="cinema-brand">Heritage <span>Short</span></h1>
            <p class="cinema-tagline">Turn a family memory into an illustrated narrated short film.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.0, 1.08], gap="large")

    # -----------------------------------------------------------------------
    # Left Column — Simple Family Memory Input Card
    # -----------------------------------------------------------------------
    with left_col:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Your Family Memory</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="card-sub">Share 3–5 sentences about a cherished moment, place, or loved one.</div>',
                unsafe_allow_html=True,
            )

            story_text = st.text_area(
                "Family memory",
                placeholder="How my grandmother walked to the market in Dessie...",
                height=140,
                label_visibility="collapsed",
                key="story_input",
            )

            picker_col1, picker_col2 = st.columns(2, gap="medium")
            with picker_col1:
                language_label = st.selectbox(
                    "Narration Language",
                    options=list(LANGUAGE_MAP.keys()),
                    index=0,
                    key="language_select",
                )
            with picker_col2:
                voice_tone = st.selectbox(
                    "Voice Tone",
                    options=list(VOICE_TONE_MAP.keys()),
                    index=0,
                    key="voice_select",
                )

            uploaded_refs = st.file_uploader(
                "Optional: Upload reference image(s) for character/visual look",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="ref_photo_uploader",
            )
            saved_ref_paths: list[Path] = []
            uploaded_ref_roles: list[dict[str, Any]] = []
            align_strength = 0.0
            if uploaded_refs:
                saved_ref_paths = save_user_reference_images(
                    uploaded_refs,
                    refs_dir=REFERENCES_DIR,
                    mirror_refs_dir=REFS_DIR,
                )
                saved_names = ", ".join(p.name for p in saved_ref_paths)
                st.caption(
                    f"Saved {len(saved_ref_paths)} reference image(s) to `outputs/references/` and `outputs/refs/`: {saved_names}"
                )
                align_strength = st.slider(
                    "Visual alignment strength to primary reference image",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.55,
                    step=0.05,
                    key="ref_align_slider",
                )
                prev_cols = st.columns(min(4, len(saved_ref_paths)))
                for idx_ref, (col, ref_p) in enumerate(zip(prev_cols, saved_ref_paths), start=1):
                    with col:
                        st.image(str(ref_p), caption=ref_p.name, width="stretch")
                        selected_role = st.selectbox(
                            f"Match {ref_p.name}",
                            options=list(REF_ROLE_OPTIONS),
                            index=0,
                            key=f"ref_role_{idx_ref}_{ref_p.name}",
                        )
                        uploaded_ref_roles.append(
                            {
                                "path": ref_p,
                                "filename": ref_p.name,
                                "role_label": selected_role,
                            }
                        )

            consent_checked = st.checkbox(
                "I confirm I have permission from or for any real person mentioned or depicted in this story.",
                key="consent_checkbox",
            )
            with st.expander("Permission & AI disclosure rules"):
                st.markdown(_ethics_notice_text())

            can_submit = consent_checked and bool(story_text.strip())
            st.button(
                "Create My Family Film",
                type="primary",
                width="stretch",
                disabled=not can_submit,
                on_click=_trigger_render,
            )
            st.button(
                "Re-assemble current storyboard locally (no API calls)",
                width="stretch",
                disabled=is_rendering or (not STORYBOARD_PATH.is_file()),
                on_click=_trigger_local_reassemble,
                key="local_reassemble_btn",
            )

            warning_slot = st.empty()
            if is_rendering:
                eta_low, eta_high = _estimate_render_minutes(8)
                warning_slot.markdown(
                    _render_warning_html("an 8–10 shot film", eta_low, eta_high),
                    unsafe_allow_html=True,
                )

            progress_slot = st.empty()

            if not is_rendering:
                if st.session_state.get("keyframes_notice"):
                    st.warning(st.session_state["keyframes_notice"])
                if st.session_state.get("kaggle_notice"):
                    st.warning(st.session_state["kaggle_notice"])
                    if st.session_state.get("kaggle_raw_detail"):
                        with st.expander("View Kaggle raw output"):
                            st.code(st.session_state["kaggle_raw_detail"], language="text")
                if st.session_state.get("last_render_success"):
                    st.success(st.session_state["last_render_success"])
                if st.session_state.get("last_render_error"):
                    st.error(st.session_state["last_render_error"])

    # -----------------------------------------------------------------------
    # Right Column — Screening & Download Card (truly click-blocked while rendering)
    # -----------------------------------------------------------------------
    with right_col:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Screening & Downloads</div>', unsafe_allow_html=True)

            film_9x16 = FINAL_DIR / "film_9x16.mp4"
            film_16x9 = FINAL_DIR / "film_16x9.mp4"

            if is_rendering:
                st.markdown('<span class="lock-marker"></span>', unsafe_allow_html=True)

            fmt_choice = st.radio(
                "Preview format",
                options=[
                    "Vertical (9:16 · WhatsApp / TikTok)",
                    "Widescreen (16:9 · YouTube / TV)",
                ],
                horizontal=True,
                label_visibility="collapsed",
                disabled=is_rendering,
            )
            selected_video = film_9x16 if fmt_choice.startswith("Vertical") else film_16x9

            if is_rendering:
                st.markdown(
                    """
                    <div class="locked-theater-box">
                        <div class="empty-theater-title">Rendering in Progress</div>
                        <div class="empty-theater-sub">
                            Screening playback, downloads, and storyboard inspection are locked until your film finishes rendering.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif selected_video.is_file():
                prov_rows, disk_wan, disk_ff, disk_reason = _load_disk_shot_provenance()
                sess_motion = st.session_state.get("last_motion_summary")
                if sess_motion:
                    badge_wan = int(sess_motion.get("wan22_count", 0))
                    badge_ff = int(sess_motion.get("ffmpeg_count", 0))
                    badge_reason = sess_motion.get("reason_code")
                    banner_notice = sess_motion.get("notice") or st.session_state.get("kaggle_notice")
                    banner_raw = sess_motion.get("raw_detail") or st.session_state.get("kaggle_raw_detail")
                else:
                    badge_wan, badge_ff, badge_reason = disk_wan, disk_ff, disk_reason
                    banner_notice = st.session_state.get("kaggle_notice")
                    banner_raw = st.session_state.get("kaggle_raw_detail")

                try:
                    dur_s = get_video_duration_s(selected_video)
                    in_window = 60.0 <= dur_s <= 90.0
                    badge_cls = "runtime-badge runtime-badge-ok" if in_window else "runtime-badge runtime-badge-warn"
                    window_txt = "Within 60–90s target" if in_window else "Target window: 60–90s"
                    st.markdown(
                        f'<div><span class="{badge_cls}">Runtime: {dur_s:.1f}s · {window_txt}</span></div>',
                        unsafe_allow_html=True,
                    )
                except Exception:  # noqa: BLE001
                    pass

                banner = _build_motion_result_banner(
                    badge_wan,
                    badge_ff,
                    badge_reason,
                    fallback_notice=banner_notice,
                    raw_detail=banner_raw,
                )
                if banner is not None:
                    banner_level, banner_msg = banner
                    getattr(st, banner_level)(banner_msg)

                st.video(str(selected_video))
            else:
                st.markdown(
                    """
                    <div class="empty-theater">
                        <div class="empty-theater-title">Screening Room Ready</div>
                        <div class="empty-theater-sub">
                            Share a memory on the left and click <strong>Create My Family Film</strong> to render your 9:16 and 16:9 films.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            dl_col1, dl_col2 = st.columns(2, gap="medium")
            with dl_col1:
                st.download_button(
                    label="Download 9:16 MP4",
                    data=film_9x16.read_bytes() if (film_9x16.is_file() and not is_rendering) else b"",
                    file_name="heritage_short_9x16.mp4",
                    mime="video/mp4",
                    width="stretch",
                    disabled=is_rendering or (not film_9x16.is_file()),
                    help="Ready for WhatsApp, TikTok, and Telegram",
                )
                st.caption("For WhatsApp / TikTok / Telegram")

            with dl_col2:
                st.download_button(
                    label="Download 16:9 MP4",
                    data=film_16x9.read_bytes() if (film_16x9.is_file() and not is_rendering) else b"",
                    file_name="heritage_short_16x9.mp4",
                    mime="video/mp4",
                    width="stretch",
                    disabled=is_rendering or (not film_16x9.is_file()),
                    help="Ready for YouTube and TV",
                )
                st.caption("For YouTube / TV")

            if is_rendering:
                st.button(
                    "View Generated Storyboard & Logs (Locked while rendering)",
                    disabled=True,
                    width="stretch",
                )
            else:
                with st.expander("View Shot Provenance, Storyboard & Logs"):
                    prov_rows = st.session_state.get("shot_provenance")
                    if not prov_rows:
                        prov_rows, _, _, _ = _load_disk_shot_provenance()
                    if prov_rows:
                        st.markdown("**Per-Shot Motion Provenance**")
                        st.dataframe(prov_rows, width="stretch", hide_index=True)

                    st.markdown("**`storyboard.json`**")
                    if STORYBOARD_PATH.is_file():
                        st.code(STORYBOARD_PATH.read_text(encoding="utf-8"), language="json")
                    else:
                        st.caption("No `storyboard.json` found on disk yet.")

                    st.markdown("**Latest `runs.jsonl` entries**")
                    st.code(_read_latest_logs(limit=8), language="json")

    # -----------------------------------------------------------------------
    # Execute Active Render Job After Locked UI Renders
    # -----------------------------------------------------------------------
    if st.session_state.get("pending_local_reassemble"):
        st.session_state["pending_local_reassemble"] = False
        should_rerun = False
        primary_ref_path: Path | None = (
            uploaded_ref_roles[0]["path"] if uploaded_ref_roles else None
        )
        try:
            with progress_slot.container():
                with st.status("Re-assembling current storyboard locally...", expanded=True) as status:
                    fast_res = render_local_film_fast(
                        STORYBOARD_PATH,
                        render_9x16=True,
                        render_16x9=True,
                        reference_image_path=primary_ref_path,
                        align_strength=align_strength,
                        allow_narration_api=False,
                        regenerate_keyframes=False,
                        status_callback=st.write,
                    )
                    n_shots = fast_res.get("ffmpeg_count", 8)
                    st.session_state["kaggle_notice"] = None
                    st.session_state["kaggle_reason_code"] = "ffmpeg_only"
                    st.session_state["kaggle_raw_detail"] = None
                    st.session_state["last_motion_summary"] = {
                        "wan22_count": 0,
                        "ffmpeg_count": n_shots,
                        "reason_code": "ffmpeg_only",
                        "notice": None,
                        "raw_detail": None,
                    }
                    st.session_state["shot_provenance"] = fast_res.get("provenance", [])
                    status.update(
                        label="Re-assembled both 9:16 and 16:9 films locally!",
                        state="complete",
                        expanded=False,
                    )
            exported_names = ", ".join(p.name for p in fast_res.get("exported", []))
            st.session_state["last_render_success"] = (
                f"Re-assembled locally with zero API calls ({exported_names})."
            )
            should_rerun = True
        except Exception as exc:  # noqa: BLE001
            st.session_state["last_render_error"] = _format_user_error(exc)
            should_rerun = True
        finally:
            st.session_state["is_rendering"] = False
        if should_rerun:
            st.rerun()

    if st.session_state.get("pending_render"):
        st.session_state["pending_render"] = False
        language_code = LANGUAGE_MAP[language_label]
        voice_name = VOICE_TONE_MAP[voice_tone]
        should_rerun = False

        try:
            with progress_slot.container():
                with st.status("Creating your family film...", expanded=True) as status:
                    ref_style_note: str | None = None
                    extracted_ref_profiles: list[dict[str, str]] = []
                    primary_ref_path: Path | None = (
                        uploaded_ref_roles[0]["path"] if uploaded_ref_roles else None
                    )
                    if uploaded_ref_roles:
                        st.write("0/3 · Conditioning visual palette from uploaded reference image(s)...")
                        notes: list[str] = []
                        for ref_entry in uploaded_ref_roles:
                            ref_img_path = ref_entry["path"]
                            role_label = str(ref_entry["role_label"])
                            local_palette = analyze_reference_palette_local(ref_img_path)
                            if local_palette:
                                notes.append(
                                    f"{role_label}: {local_palette}"
                                    if not role_label.startswith("Auto")
                                    else local_palette
                                )
                            extracted_ref_profiles.append(
                                {
                                    "filename": str(ref_entry["filename"]),
                                    "role_label": role_label,
                                    "visual_profile": local_palette,
                                }
                            )
                        ref_style_note = " ".join(notes).strip() or None

                    st.write("1/3 · Backing up `storyboard.json` & splitting narrative into shots...")
                    sb = _generate_family_storyboard(
                        memory_text=story_text,
                        language_code=language_code,
                        voice_name=voice_name,
                        voice_tone=voice_tone,
                        reference_style_note=ref_style_note,
                        reference_profiles=extracted_ref_profiles or None,
                    )
                    n_shots = len(sb["shots"])
                    eta_low, eta_high = _estimate_render_minutes(n_shots)
                    warning_slot.markdown(
                        _render_warning_html(f"a {n_shots}-shot film", eta_low, eta_high),
                        unsafe_allow_html=True,
                    )

                    st.write(
                        f"2/3 · Rendering {n_shots} shots locally at 1024x1024 & assembling BOTH 9:16 and 16:9 MP4s..."
                    )
                    fast_res = render_local_film_fast(
                        STORYBOARD_PATH,
                        render_9x16=True,
                        render_16x9=True,
                        reference_image_path=primary_ref_path,
                        align_strength=align_strength,
                        allow_narration_api=True,
                        regenerate_keyframes=True,
                        status_callback=st.write,
                    )
                    st.session_state["keyframes_notice"] = fast_res.get("keyframes_warning")
                    st.session_state["kaggle_notice"] = None
                    st.session_state["kaggle_reason_code"] = "ffmpeg_only"
                    st.session_state["kaggle_raw_detail"] = None
                    st.session_state["last_motion_summary"] = {
                        "wan22_count": fast_res.get("wan22_count", 0),
                        "ffmpeg_count": fast_res.get("ffmpeg_count", n_shots),
                        "reason_code": "ffmpeg_only",
                        "notice": None,
                        "raw_detail": None,
                    }
                    st.session_state["shot_provenance"] = fast_res.get("provenance", [])
                    status.update(
                        label="Your family film is ready to screen!",
                        state="complete",
                        expanded=False,
                    )
            exported_names = ", ".join(p.name for p in fast_res.get("exported", []))
            if fast_res.get("keyframes_warning"):
                st.session_state["last_render_success"] = (
                    f"Film assembled locally ({exported_names}), with a keyframe warning shown above."
                )
            else:
                st.session_state["last_render_success"] = (
                    f"Film rendered locally via FFmpeg ({exported_names})."
                )
            should_rerun = True
        except Exception as exc:  # noqa: BLE001
            st.session_state["last_render_error"] = _format_user_error(exc)
            should_rerun = True
        finally:
            st.session_state["is_rendering"] = False

        if should_rerun:
            st.rerun()


if __name__ == "__main__":
    main()
