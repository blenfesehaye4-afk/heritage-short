"""Keyframes stage: generate character reference sheet and per-shot keyframes via Cloudflare Workers AI."""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import io
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Sequence

from PIL import Image
import requests

from pipeline.cache import StageCache
from pipeline.config import (
    KEYFRAMES_DIR,
    REFS_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
    get_cloudflare_credentials,
)
from pipeline.logger import RunLogger
from pipeline.validate import validate_storyboard

DEFAULT_IMAGE_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
FLUX1_SCHNELL_MODEL = "@cf/black-forest-labs/flux-1-schnell"
SUPPORTED_IMAGE_MODELS = (
    "@cf/black-forest-labs/flux-2-klein-4b",
    "@cf/black-forest-labs/flux-2-klein-9b",
    FLUX1_SCHNELL_MODEL,
)

DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_NUM_STEPS = 4
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

GLOBAL_STYLE_SUFFIX = (
    "warm 35mm golden-hour Ethiopian highland village film still, "
    "soft natural grain, consistent colour palette"
)

MODEL_EST_COST_USD: dict[str, float] = {
    "@cf/black-forest-labs/flux-2-klein-4b": 0.003,
    "@cf/black-forest-labs/flux-2-klein-9b": 0.006,
    "@cf/black-forest-labs/flux-1-schnell": 0.002,
}

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeyframeResult:
    """Result for a single generated or cached image artifact."""

    shot_id: str
    output_path: Path
    model: str
    seed: int
    cache_hit: bool
    latency_s: float
    est_cost_usd: float


def _sha256_file_hex(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deterministic_ref_seed(character_sheet_prompt: str, style_block: str) -> int:
    raw = f"{character_sheet_prompt}\n{style_block}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") % 1_000_000


def compose_prompt(
    subject_prompt: str,
    style_block: str,
    *,
    character_description: str = "",
    centered: bool = True,
) -> str:
    """Deterministically combine locked character profile, shot prompt, style_block, and global style suffix."""
    parts: list[str] = []
    char_clean = character_description.strip()
    subj_clean = subject_prompt.strip()
    if char_clean and char_clean not in subj_clean:
        parts.append(char_clean)
    if subj_clean:
        parts.append(subj_clean)
    style_clean = style_block.strip()
    if style_clean:
        parts.append(style_clean)
    if GLOBAL_STYLE_SUFFIX.lower() not in " ".join(parts).lower():
        parts.append(GLOBAL_STYLE_SUFFIX)
    if centered:
        parts.append(
            "Centered cinematic composition, main subject framed cleanly in the middle third with generous headroom, no split screen, no borders, no text."
        )
    return " ".join(parts)


def is_flux2_model(model_id: str) -> bool:
    """Return True if the model uses Cloudflare FLUX.2 multipart/form-data schema."""
    return "flux-2" in model_id.lower()


def _build_cloudflare_url(account_id: str, model_id: str) -> str:
    return f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model_id}"


def _redact_token(text: str, api_token: str) -> str:
    if api_token and len(api_token) >= 4:
        return text.replace(api_token, "[REDACTED_TOKEN]")
    return text


def _extract_png_bytes(response: requests.Response) -> bytes:
    """Decode Cloudflare Workers AI image response (JSON base64 or raw image bytes) to valid PNG."""
    content_type = (response.headers.get("Content-Type") or "").lower()
    raw_bytes: bytes | None = None

    if "application/json" in content_type or response.content.lstrip().startswith(b"{"):
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON in Cloudflare AI response: {exc}") from exc

        if isinstance(payload, dict) and payload.get("success") is False:
            errors = payload.get("errors") or payload
            raise RuntimeError(f"Cloudflare AI API returned error: {errors}")

        image_b64: str | None = None
        if isinstance(payload, dict):
            result = payload.get("result")
            if isinstance(result, dict) and isinstance(result.get("image"), str):
                image_b64 = result["image"]
            elif isinstance(payload.get("image"), str):
                image_b64 = payload["image"]

        if not image_b64:
            raise RuntimeError("Cloudflare JSON response did not include a base64 'image' field.")
        raw_bytes = base64.b64decode(image_b64)
    else:
        raw_bytes = response.content

    if not raw_bytes:
        raise RuntimeError("Cloudflare AI response contained empty image payload.")

    # Normalize any valid image format (PNG, JPEG, WebP) into a guaranteed valid PNG.
    with Image.open(io.BytesIO(raw_bytes)) as img:
        out_buf = io.BytesIO()
        img.save(out_buf, format="PNG")
        return out_buf.getvalue()


def call_cloudflare_image_api(
    *,
    model_id: str,
    prompt: str,
    seed: int,
    account_id: str,
    api_token: str,
    reference_image_path: Path | None = None,
    reference_image_paths: Sequence[Path] | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    num_steps: int = DEFAULT_NUM_STEPS,
    max_retries: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    timeout_s: float = 120.0,
    post_fn: Callable[..., requests.Response] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> bytes:
    """Call Cloudflare Workers AI image endpoint with schema handling and exponential backoff."""
    http_post = post_fn or requests.post
    sleeper = sleep_fn or time.sleep
    url = _build_cloudflare_url(account_id, model_id)
    headers = {"Authorization": f"Bearer {api_token}"}

    resolved_paths: list[Path] = []
    raw_paths = (
        list(reference_image_paths)
        if reference_image_paths is not None
        else ([reference_image_path] if reference_image_path is not None else [])
    )
    for ref_p in raw_paths:
        if ref_p is None:
            continue
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference image not found: {ref_p}")
        resolved_paths.append(ref_p)

    ref_payloads: list[tuple[str, bytes]] = [
        (ref_p.name, ref_p.read_bytes()) for ref_p in resolved_paths[:4]
    ]

    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            if is_flux2_model(model_id):
                # Do NOT manually set Content-Type; requests adds multipart boundary automatically.
                files: list[tuple[str, tuple[str | None, Any, str] | tuple[None, str]]] = [
                    ("prompt", (None, prompt)),
                    ("width", (None, str(width))),
                    ("height", (None, str(height))),
                    ("seed", (None, str(seed))),
                ]
                for ref_idx, (ref_name, ref_bytes) in enumerate(ref_payloads):
                    files.append((f"input_image_{ref_idx}", (ref_name, ref_bytes, "image/png")))
                response = http_post(url, headers=headers, files=files, timeout=timeout_s)
            else:
                json_payload: dict[str, Any] = {
                    "prompt": prompt,
                    "seed": int(seed),
                    "num_steps": int(num_steps),
                }
                response = http_post(url, headers=headers, json=json_payload, timeout=timeout_s)

            if response.status_code in RETRYABLE_STATUS_CODES:
                err_msg = _redact_token(
                    f"HTTP {response.status_code} from Cloudflare AI ({model_id}): {response.text[:300]}",
                    api_token,
                )
                raise requests.HTTPError(err_msg, response=response)

            if response.status_code >= 400:
                err_msg = _redact_token(
                    f"HTTP {response.status_code} from Cloudflare AI ({model_id}): {response.text[:300]}",
                    api_token,
                )
                raise RuntimeError(err_msg)

            return _extract_png_bytes(response)
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            resp = getattr(exc, "response", None)
            if isinstance(exc, requests.HTTPError) and resp is not None:
                if resp.status_code not in RETRYABLE_STATUS_CODES:
                    raise RuntimeError(_redact_token(str(exc), api_token)) from exc

            last_exc = exc
            if attempt >= max_retries:
                break

            delay = min(max_delay, base_delay * (2**attempt))
            _LOGGER.warning(
                "Transient Cloudflare error on model=%s (attempt %d/%d); retrying in %.2fs: %s",
                model_id,
                attempt + 1,
                max_retries + 1,
                delay,
                _redact_token(str(exc), api_token),
            )
            if delay > 0:
                sleeper(delay)

    raise RuntimeError(
        f"Cloudflare AI request failed after {max_retries + 1} attempts ({model_id}): "
        f"{_redact_token(str(last_exc), api_token)}"
    ) from last_exc


def _generate_cached_image(
    *,
    stage: str,
    shot_id: str,
    output_path: Path,
    model_id: str,
    prompt: str,
    seed: int,
    reference_image_path: Path | None = None,
    reference_image_paths: Sequence[Path] | None = None,
    cache: StageCache,
    run_logger: RunLogger,
    credentials_fn: Callable[[], tuple[str, str]],
    post_fn: Callable[..., requests.Response] | None,
    sleep_fn: Callable[[float], None] | None,
    max_retries: int,
    base_delay: float,
) -> KeyframeResult:
    ref_paths: list[Path] = (
        [p for p in reference_image_paths if p is not None]
        if reference_image_paths is not None
        else ([reference_image_path] if reference_image_path is not None else [])
    )
    ref_shas = [_sha256_file_hex(p) for p in ref_paths]
    ref_sha_value: Any = (
        ref_shas[0] if len(ref_shas) == 1 else (ref_shas if ref_shas else None)
    )
    cache_inputs = {
        "model": model_id,
        "prompt": prompt,
        "seed": int(seed),
        "reference_image_sha256": ref_sha_value,
    }
    file_deps = ref_paths if ref_paths else None
    unit_cost = MODEL_EST_COST_USD.get(model_id, 0.004)

    t0 = time.perf_counter()
    hit, input_hash, _ = cache.check(
        stage=stage,
        shot_id=shot_id,
        output_path=output_path,
        inputs=cache_inputs,
        file_deps=file_deps,
    )

    if hit:
        latency_s = time.perf_counter() - t0
        run_logger.log(
            stage=stage,
            shot_id=shot_id,
            model=model_id,
            params={
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "use_reference": bool(ref_paths),
                "reference_count": len(ref_paths),
            },
            seed=seed,
            latency_s=latency_s,
            est_cost_usd=0.0,
            cache_hit=True,
            status="ok",
        )
        return KeyframeResult(
            shot_id=shot_id,
            output_path=output_path,
            model=model_id,
            seed=seed,
            cache_hit=True,
            latency_s=latency_s,
            est_cost_usd=0.0,
        )

    api_token = ""
    try:
        account_id, api_token = credentials_fn()
        png_bytes = call_cloudflare_image_api(
            model_id=model_id,
            prompt=prompt,
            seed=seed,
            account_id=account_id,
            api_token=api_token,
            reference_image_paths=ref_paths or None,
            max_retries=max_retries,
            base_delay=base_delay,
            post_fn=post_fn,
            sleep_fn=sleep_fn,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)
        cache.write_meta(
            stage=stage,
            shot_id=shot_id,
            output_path=output_path,
            input_hash=input_hash,
            extra={
                "model": model_id,
                "seed": int(seed),
                "reference_image_sha256": ref_sha_value,
            },
        )
        latency_s = time.perf_counter() - t0
        run_logger.log(
            stage=stage,
            shot_id=shot_id,
            model=model_id,
            params={
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "use_reference": bool(ref_paths),
                "reference_count": len(ref_paths),
            },
            seed=seed,
            latency_s=latency_s,
            est_cost_usd=unit_cost,
            cache_hit=False,
            status="ok",
        )
        return KeyframeResult(
            shot_id=shot_id,
            output_path=output_path,
            model=model_id,
            seed=seed,
            cache_hit=False,
            latency_s=latency_s,
            est_cost_usd=unit_cost,
        )
    except Exception as exc:  # noqa: BLE001
        latency_s = time.perf_counter() - t0
        err_msg = _redact_token(str(exc), api_token)
        run_logger.log(
            stage=stage,
            shot_id=shot_id,
            model=model_id,
            params={
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "use_reference": bool(ref_paths),
                "reference_count": len(ref_paths),
            },
            seed=seed,
            latency_s=latency_s,
            est_cost_usd=0.0,
            cache_hit=False,
            status="error",
            error=err_msg,
        )
        raise


def _resolve_default_ref_model(storyboard: dict[str, Any]) -> str:
    """Pick the first FLUX.2 model used by shots in storyboard, falling back to DEFAULT_IMAGE_MODEL."""
    for shot in storyboard.get("shots", []):
        candidate = str(shot.get("image_model") or "").strip()
        if candidate and is_flux2_model(candidate):
            return candidate
    return DEFAULT_IMAGE_MODEL


def _normalize_char_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _build_profile_index(project: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, tuple[int, dict[str, Any]]]]:
    profiles = [p for p in (project.get("character_profiles") or []) if isinstance(p, dict)]
    index: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, prof in enumerate(profiles):
        key_norm = _normalize_char_key(str(prof.get("key") or ""))
        label_norm = _normalize_char_key(str(prof.get("label") or ""))
        if key_norm:
            index[key_norm] = (idx, prof)
        if label_norm and label_norm not in index:
            index[label_norm] = (idx, prof)
    return profiles, index


def _resolve_shot_character_description(
    shot: dict[str, Any],
    project: dict[str, Any],
    profile_index: dict[str, tuple[int, dict[str, Any]]],
) -> str:
    """Resolve locked character description(s) verbatim for the character(s) appearing in a shot."""
    shot_chars = [str(c) for c in (shot.get("characters") or []) if str(c).strip()]
    seen_descs: list[str] = []
    if shot_chars and profile_index:
        for raw_char in shot_chars:
            matched = profile_index.get(_normalize_char_key(raw_char))
            if matched:
                desc = str(matched[1].get("description") or "").strip()
                if desc and desc not in seen_descs:
                    seen_descs.append(desc)
        if seen_descs:
            return " ".join(seen_descs)

    char_bible = str(project.get("character_bible") or "").strip()
    if char_bible and (shot_chars or shot.get("use_reference")):
        return char_bible
    return ""


def _resolve_shot_reference_paths(
    shot: dict[str, Any],
    *,
    model_id: str,
    out_refs: Path,
    ref_path: Path,
    char_ref_paths: dict[str, Path],
    profile_index: dict[str, tuple[int, dict[str, Any]]],
) -> list[Path]:
    """Select only the reference image(s) matching the characters present in this shot."""
    if not shot.get("use_reference") or not is_flux2_model(model_id):
        return []

    resolved: list[Path] = []
    seen: set[Path] = set()

    def _add_if_exists(candidate: Path | None) -> None:
        if candidate is None:
            return
        try:
            norm = candidate.resolve()
        except OSError:
            norm = candidate
        if candidate.is_file() and norm not in seen:
            seen.add(norm)
            resolved.append(candidate)

    explicit_refs = [str(r).strip() for r in (shot.get("reference_images") or []) if str(r).strip()]
    if explicit_refs:
        for ref_item in explicit_refs:
            direct = Path(ref_item)
            cand = direct if direct.is_file() else (out_refs / direct.name)
            _add_if_exists(cand)
        if resolved:
            return resolved

    shot_chars = [str(c) for c in (shot.get("characters") or []) if str(c).strip()]
    if shot_chars and profile_index:
        for raw_char in shot_chars:
            matched = profile_index.get(_normalize_char_key(raw_char))
            if not matched:
                continue
            prof_key = str(matched[1].get("key") or "")
            _add_if_exists(char_ref_paths.get(prof_key))
        return resolved

    _add_if_exists(ref_path)
    return resolved


def run_keyframes_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    refs_dir: Path | str = REFS_DIR,
    keyframes_dir: Path | str = KEYFRAMES_DIR,
    ref_candidates: int = 0,
    ref_model: str | None = None,
    cache: StageCache | None = None,
    logger: RunLogger | None = None,
    credentials_fn: Callable[[], tuple[str, str]] = get_cloudflare_credentials,
    post_fn: Callable[..., requests.Response] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    max_retries: int = 4,
    base_delay: float = 1.0,
) -> dict[str, Any]:
    """Generate character reference sheet (Step A) and shot keyframes (Step B)."""
    ensure_output_dirs()
    storyboard = validate_storyboard(storyboard_path)
    out_refs = Path(refs_dir)
    out_kf = Path(keyframes_dir)
    out_refs.mkdir(parents=True, exist_ok=True)
    out_kf.mkdir(parents=True, exist_ok=True)

    stage_cache = cache or StageCache()
    run_logger = logger or RunLogger()
    resolved_ref_model = ref_model or _resolve_default_ref_model(storyboard)

    project = storyboard["project"]
    style_block = project["style_block"]
    ref_prompt = compose_prompt(project["character_sheet_prompt"], style_block, centered=True)
    base_ref_seed = _deterministic_ref_seed(project["character_sheet_prompt"], style_block)

    # Step A: Reuse user-uploaded character_sheet.png if seeded from user_ref_1.png;
    # otherwise generate deterministic golden character reference sheet.
    ref_path = out_refs / "character_sheet.png"
    ref_result: KeyframeResult | None = None
    ref_meta_path = stage_cache.meta_path_for(ref_path)
    if ref_path.is_file() and ref_meta_path.is_file():
        try:
            ref_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ref_meta = {}
        extra_meta = ref_meta.get("extra") if isinstance(ref_meta, dict) else None
        seeded_name = (
            str(extra_meta.get("seeded_from_user_ref") or "").strip()
            if isinstance(extra_meta, dict)
            else ""
        )
        if seeded_name:
            seeded_src = out_refs / Path(seeded_name).name
            t_seed = time.perf_counter()
            hit_seed, _, _ = stage_cache.check(
                stage="refs",
                shot_id="character_sheet",
                output_path=ref_path,
                inputs={
                    "seeded_from_user_ref": Path(seeded_name).name,
                    "reference_image_sha256": extra_meta.get("reference_image_sha256"),
                },
                file_deps=[seeded_src] if seeded_src.is_file() else None,
            )
            if hit_seed:
                seed_latency = time.perf_counter() - t_seed
                run_logger.log(
                    stage="refs",
                    shot_id="character_sheet",
                    model="user_upload",
                    params={
                        "width": DEFAULT_WIDTH,
                        "height": DEFAULT_HEIGHT,
                        "use_reference": True,
                        "seeded_from_user_ref": Path(seeded_name).name,
                    },
                    seed=0,
                    latency_s=seed_latency,
                    est_cost_usd=0.0,
                    cache_hit=True,
                    status="ok",
                )
                ref_result = KeyframeResult(
                    shot_id="character_sheet",
                    output_path=ref_path,
                    model="user_upload",
                    seed=0,
                    cache_hit=True,
                    latency_s=seed_latency,
                    est_cost_usd=0.0,
                )

    if ref_result is None:
        ref_result = _generate_cached_image(
            stage="refs",
            shot_id="character_sheet",
            output_path=ref_path,
            model_id=resolved_ref_model,
            prompt=ref_prompt,
            seed=base_ref_seed,
            reference_image_path=None,
            cache=stage_cache,
            run_logger=run_logger,
            credentials_fn=credentials_fn,
            post_fn=post_fn,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
            base_delay=base_delay,
        )

    candidate_results: list[KeyframeResult] = []
    if ref_candidates > 0:
        for idx in range(ref_candidates):
            cand_seed = base_ref_seed + idx + 1
            cand_path = out_refs / f"character_sheet_seed_{cand_seed}.png"
            cand_results = _generate_cached_image(
                stage="refs",
                shot_id=f"character_sheet_seed_{cand_seed}",
                output_path=cand_path,
                model_id=resolved_ref_model,
                prompt=ref_prompt,
                seed=cand_seed,
                reference_image_path=None,
                cache=stage_cache,
                run_logger=run_logger,
                credentials_fn=credentials_fn,
                post_fn=post_fn,
                sleep_fn=sleep_fn,
                max_retries=max_retries,
                base_delay=base_delay,
            )
            candidate_results.append(cand_results)

    # Step A2: Map per-character reference images (uploaded user_ref_*.png or isolated portraits).
    profiles, profile_index = _build_profile_index(project)
    char_ref_paths: dict[str, Path] = {}
    if profiles:
        needed_char_keys: set[str] = set()
        for shot in storyboard["shots"]:
            if not shot.get("use_reference"):
                continue
            for raw_char in (shot.get("characters") or []):
                matched = profile_index.get(_normalize_char_key(str(raw_char)))
                if matched:
                    needed_char_keys.add(str(matched[1].get("key") or ""))

        for idx, prof in enumerate(profiles):
            pkey = str(prof.get("key") or "")
            ref_img_spec = str(prof.get("reference_image") or "").strip()
            if ref_img_spec:
                cand_path = Path(ref_img_spec)
                if not cand_path.is_file():
                    cand_path = out_refs / Path(ref_img_spec).name
                if cand_path.is_file():
                    char_ref_paths[pkey] = cand_path
                    continue

            if idx == 0:
                char_ref_paths[pkey] = ref_path
            elif pkey in needed_char_keys and str(prof.get("description") or "").strip():
                safe_key = _normalize_char_key(pkey) or f"char_{idx}"
                iso_path = out_refs / f"ref_{safe_key}.png"
                iso_prompt = compose_prompt(
                    f"Single-subject studio reference portrait only: {prof['description'].strip()}",
                    style_block,
                    centered=True,
                )
                iso_seed = _deterministic_ref_seed(prof["description"], style_block)
                _generate_cached_image(
                    stage="refs",
                    shot_id=f"ref_{safe_key}",
                    output_path=iso_path,
                    model_id=resolved_ref_model,
                    prompt=iso_prompt,
                    seed=iso_seed,
                    reference_image_path=None,
                    cache=stage_cache,
                    run_logger=run_logger,
                    credentials_fn=credentials_fn,
                    post_fn=post_fn,
                    sleep_fn=sleep_fn,
                    max_retries=max_retries,
                    base_delay=base_delay,
                )
                char_ref_paths[pkey] = iso_path

    # Step B: Generate shot keyframes.
    keyframe_results: list[KeyframeResult] = []
    for shot in storyboard["shots"]:
        shot_id = shot["id"]
        model_id = shot.get("image_model") or DEFAULT_IMAGE_MODEL
        char_desc = _resolve_shot_character_description(shot, project, profile_index)
        full_prompt = compose_prompt(
            shot["image_prompt"],
            style_block,
            character_description=char_desc,
            centered=True,
        )
        use_ref = bool(shot["use_reference"])
        if use_ref and not is_flux2_model(model_id):
            _LOGGER.warning(
                "Shot %s has use_reference=True with non-FLUX.2 model %s; generating without multipart reference.",
                shot_id,
                model_id,
            )
        attach_refs = _resolve_shot_reference_paths(
            shot,
            model_id=model_id,
            out_refs=out_refs,
            ref_path=ref_path,
            char_ref_paths=char_ref_paths,
            profile_index=profile_index,
        )

        res = _generate_cached_image(
            stage="keyframes",
            shot_id=shot_id,
            output_path=out_kf / f"{shot_id}.png",
            model_id=model_id,
            prompt=full_prompt,
            seed=int(shot["seed"]),
            reference_image_paths=attach_refs or None,
            cache=stage_cache,
            run_logger=run_logger,
            credentials_fn=credentials_fn,
            post_fn=post_fn,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
            base_delay=base_delay,
        )
        keyframe_results.append(res)

    return {
        "reference_sheet": ref_result,
        "reference_candidates": candidate_results,
        "keyframes": keyframe_results,
        "total_est_cost_usd": round(
            ref_result.est_cost_usd
            + sum(c.est_cost_usd for c in candidate_results)
            + sum(k.est_cost_usd for k in keyframe_results),
            6,
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_keyframes [storyboard.json] [--ref-candidates N]`."""
    parser = argparse.ArgumentParser(description="Generate character reference and shot keyframes.")
    parser.add_argument(
        "storyboard",
        nargs="?",
        default=str(STORYBOARD_PATH),
        help="Path to storyboard JSON (default: storyboard.json)",
    )
    parser.add_argument(
        "--ref-candidates",
        type=int,
        default=0,
        help="Optional number of additional reference sheet seed candidates to generate.",
    )
    args = parser.parse_args(argv)

    summary = run_keyframes_stage(
        Path(args.storyboard),
        refs_dir=REFS_DIR,
        keyframes_dir=KEYFRAMES_DIR,
        ref_candidates=args.ref_candidates,
    )
    hits = sum(1 for k in summary["keyframes"] if k.cache_hit)
    print(
        f"Keyframes complete: {len(summary['keyframes'])} shots "
        f"({hits} cache hits), ref={summary['reference_sheet'].output_path.as_posix()}, "
        f"est_cost=${summary['total_est_cost_usd']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
