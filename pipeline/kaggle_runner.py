"""Kaggle Wan 2.2 runner with failure classification, secret redaction, and status callbacks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable

from pipeline.config import (
    DEFAULT_KAGGLE_KERNEL_SLUG,
    KEYFRAMES_DIR,
    ROOT_DIR,
    SHOTS_WAN_DIR,
    STORYBOARD_PATH,
)

WAN_NOTEBOOK_SRC = ROOT_DIR / "notebooks" / "kaggle_wan22_i2v.py"
_QUOTA_WORD_RE = re.compile(r"\b30\b")


def _read_access_token_file(
    access_token_path: Path | None = None,
) -> tuple[str | None, str | None]:
    """Read token and optional username from ~/.kaggle/access_token."""
    token_path = access_token_path or (Path.home() / ".kaggle" / "access_token")
    try:
        if not token_path.is_file():
            return None, None
        raw = token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, None
    if not raw:
        return None, None
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw, None
        if isinstance(data, dict):
            tok = str(
                data.get("token") or data.get("access_token") or data.get("key") or ""
            ).strip()
            user = str(data.get("username") or "").strip() or None
            return (tok or None), user
    return raw, None


def _read_kaggle_json() -> dict[str, Any] | None:
    """Safely read ~/.kaggle/kaggle.json, returning None on missing/unreadable file."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    try:
        if not kaggle_json.is_file():
            return None
        data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _collect_kaggle_secrets(extra_key: str | None = None) -> list[str]:
    secrets: list[str] = []
    if extra_key and extra_key.strip():
        secrets.append(extra_key.strip())
    for var in ("KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            secrets.append(val)

    data = _read_kaggle_json()
    if data is not None:
        for field in ("key", "token", "access_token"):
            key_val = str(data.get(field) or "").strip()
            if key_val:
                secrets.append(key_val)

    access_tok, _ = _read_access_token_file()
    if access_tok:
        secrets.append(access_tok)

    return sorted(set(secrets), key=len, reverse=True)


def redact_kaggle_secrets(text: str, *, kaggle_key: str | None = None) -> str:
    """Scrub KAGGLE_KEY and token strings from diagnostic text."""
    sanitized = text or ""
    for secret in _collect_kaggle_secrets(kaggle_key):
        if len(secret) >= 4:
            sanitized = sanitized.replace(secret, "[REDACTED_KAGGLE_KEY]")
    return sanitized


def classify_kaggle_failure(
    raw_error: str,
    *,
    kaggle_key: str | None = None,
) -> tuple[str, str]:
    """Map raw Kaggle CLI/API output or kernel errors to (reason_code, user_message)."""
    sanitized = redact_kaggle_secrets(raw_error or "", kaggle_key=kaggle_key).strip()
    lower = sanitized.lower()

    if (
        "gpu quota" in lower
        or "weekly limit" in lower
        or "quota" in lower
        or "accelerator" in lower
        or "429" in lower
        or _QUOTA_WORD_RE.search(lower)
    ):
        return (
            "kaggle_gpu_quota_exhausted",
            "Kaggle's 30-hour weekly GPU quota is finished. Automatically falling back to local FFmpeg so your video still generates.",
        )

    if (
        "401" in lower
        or "403" in lower
        or "unauthorized" in lower
        or "credentials" in lower
    ):
        return (
            "kaggle_auth_error",
            "Kaggle API authentication failed. Automatically falling back to local FFmpeg.",
        )

    if "timeout" in lower or "timed out" in lower:
        return (
            "kaggle_timeout",
            "Kaggle Wan 2.2 timed out before finishing. Automatically falling back to local FFmpeg for remaining shots.",
        )

    short_detail = " ".join(sanitized.splitlines()).strip()
    if len(short_detail) > 140:
        short_detail = short_detail[:137] + "..."
    if not short_detail:
        short_detail = "unknown error"

    return (
        "kaggle_runtime_error",
        f"Kaggle Wan 2.2 stopped ({short_detail}). Automatically falling back to local FFmpeg.",
    )


def has_kaggle_credentials() -> tuple[bool, str | None]:
    """Return (True, secret) when any valid Kaggle auth config is present."""
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if user and key:
        return True, key

    api_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if api_token:
        return True, api_token

    data = _read_kaggle_json()
    if data is not None:
        json_key = str(
            data.get("key") or data.get("token") or data.get("access_token") or ""
        ).strip()
        if data.get("username") and json_key:
            return True, json_key

    access_tok, _ = _read_access_token_file()
    if access_tok:
        return True, access_tok

    return False, key or api_token or None


_has_kaggle_credentials = has_kaggle_credentials


def _resolve_kaggle_username(
    command_runner: Callable[..., subprocess.CompletedProcess[str]],
) -> str:
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if user:
        return user

    data = _read_kaggle_json()
    if data is not None:
        user = str(data.get("username") or "").strip()
        if user:
            return user

    _, tok_user = _read_access_token_file()
    if tok_user:
        return tok_user

    if command_runner is subprocess.run:
        try:
            proc = command_runner(
                ["kaggle", "config", "view"],
                capture_output=True,
                text=True,
                check=False,
            )
            match = re.search(r"username:\s*([^\s]+)", proc.stdout or "", re.IGNORECASE)
            if match and match.group(1).lower() not in {"none", "null", "unset"}:
                return match.group(1).strip()
        except OSError:
            pass

    return ""


def _emit(
    callback: Callable[[str, str], None] | None,
    code: str,
    message: str,
) -> None:
    if callback is not None:
        callback(code, message)


def resolve_kaggle_kernel_slug(
    kernel_slug: str | None = None,
    *,
    username: str | None = None,
) -> str:
    """Resolve the Wan 2.2 Kaggle kernel slug, defaulting to bellyfy/heritage-short-wan-2-2-i2v."""
    if kernel_slug and kernel_slug.strip():
        return kernel_slug.strip()
    env_slug = os.environ.get("KAGGLE_KERNEL_SLUG", "").strip()
    if env_slug:
        return env_slug
    clean_user = (username or "").strip()
    if clean_user:
        return f"{clean_user}/heritage-short-wan-2-2-i2v"
    return DEFAULT_KAGGLE_KERNEL_SLUG


def _list_existing_wan_clips(shots_wan_dir: Path) -> list[str]:
    if not shots_wan_dir.is_dir():
        return []
    return sorted(p.name for p in shots_wan_dir.glob("*.mp4"))


def run_wan22_on_kaggle(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    keyframes_dir: Path | str = KEYFRAMES_DIR,
    shots_wan_dir: Path | str = SHOTS_WAN_DIR,
    status_callback: Callable[[str, str], None] | None = None,
    command_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    poll_interval_s: float = 15.0,
    timeout_s: float = 1800.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    dataset_slug: str | None = None,
    kernel_slug: str | None = None,
) -> dict[str, Any]:
    """Run Wan 2.2 image-to-video on Kaggle GPU and return structured status + clips."""
    sb_path = Path(storyboard_path)
    kf_dir = Path(keyframes_dir)
    wan_dir = Path(shots_wan_dir)
    wan_dir.mkdir(parents=True, exist_ok=True)

    _emit(status_callback, "kaggle_uploading", "Uploading keyframes to Kaggle...")

    has_creds, kaggle_key = _has_kaggle_credentials()
    if not has_creds:
        raw = (
            "Missing Kaggle API credentials "
            "(KAGGLE_API_TOKEN, ~/.kaggle/access_token, KAGGLE_USERNAME / KAGGLE_KEY, or ~/.kaggle/kaggle.json)."
        )
        code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
        _emit(status_callback, code, msg)
        return {
            "ok": False,
            "reason_code": code,
            "user_message": msg,
            "raw_detail": redact_kaggle_secrets(raw, kaggle_key=kaggle_key),
            "clips": _list_existing_wan_clips(wan_dir),
        }

    if command_runner is subprocess.run and shutil.which("kaggle") is None:
        raw = "Kaggle CLI binary not found on PATH; cannot push remote GPU kernel."
        code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
        _emit(status_callback, code, msg)
        return {
            "ok": False,
            "reason_code": code,
            "user_message": msg,
            "raw_detail": raw,
            "clips": _list_existing_wan_clips(wan_dir),
        }

    username = _resolve_kaggle_username(command_runner)
    owner = username or "bellyfy"

    ds_slug = (
        dataset_slug
        or os.environ.get("KAGGLE_DATASET_SLUG", "").strip()
        or f"{owner}/heritage-short-keyframes"
    )
    kn_slug = resolve_kaggle_kernel_slug(kernel_slug, username=username)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            ds_dir = tmp_root / "dataset"
            kn_dir = tmp_root / "kernel"
            ds_dir.mkdir(parents=True, exist_ok=True)
            kn_dir.mkdir(parents=True, exist_ok=True)

            if sb_path.is_file():
                shutil.copy2(sb_path, ds_dir / "storyboard.json")
            kf_out = ds_dir / "outputs" / "keyframes"
            kf_out.mkdir(parents=True, exist_ok=True)
            if kf_dir.is_dir():
                for png in sorted(kf_dir.glob("*.png")):
                    shutil.copy2(png, kf_out / png.name)

            ds_meta = {
                "title": "Heritage Short Keyframes",
                "id": ds_slug,
                "licenses": [{"name": "CC0-1.0"}],
            }
            (ds_dir / "dataset-metadata.json").write_text(
                json.dumps(ds_meta, indent=2),
                encoding="utf-8",
            )

            # Create or update dataset
            push_ds = command_runner(
                ["kaggle", "datasets", "version", "-p", str(ds_dir), "-m", "Update keyframes", "--dir-mode", "zip"],
                capture_output=True,
                text=True,
                check=False,
            )
            if push_ds.returncode != 0:
                create_ds = command_runner(
                    ["kaggle", "datasets", "create", "-p", str(ds_dir), "--dir-mode", "zip"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if create_ds.returncode != 0:
                    raw = f"{push_ds.stdout}\n{push_ds.stderr}\n{create_ds.stdout}\n{create_ds.stderr}".strip()
                    code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
                    _emit(status_callback, code, msg)
                    return {
                        "ok": False,
                        "reason_code": code,
                        "user_message": msg,
                        "raw_detail": redact_kaggle_secrets(raw, kaggle_key=kaggle_key),
                        "clips": _list_existing_wan_clips(wan_dir),
                    }

            if WAN_NOTEBOOK_SRC.is_file():
                shutil.copy2(WAN_NOTEBOOK_SRC, kn_dir / "kaggle_wan22_i2v.py")
            else:
                (kn_dir / "kaggle_wan22_i2v.py").write_text(
                    "print('Missing kaggle_wan22_i2v.py')\n",
                    encoding="utf-8",
                )

            kn_meta = {
                "id": kn_slug,
                "title": "Heritage Short Wan 2.2 I2V",
                "code_file": "kaggle_wan22_i2v.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_internet": "true",
                "dataset_sources": [ds_slug],
            }
            (kn_dir / "kernel-metadata.json").write_text(
                json.dumps(kn_meta, indent=2),
                encoding="utf-8",
            )

            push_kn = command_runner(
                ["kaggle", "kernels", "push", "-p", str(kn_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if push_kn.returncode != 0:
                raw = f"{push_kn.stdout}\n{push_kn.stderr}".strip()
                code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
                _emit(status_callback, code, msg)
                return {
                    "ok": False,
                    "reason_code": code,
                    "user_message": msg,
                    "raw_detail": redact_kaggle_secrets(raw, kaggle_key=kaggle_key),
                    "clips": _list_existing_wan_clips(wan_dir),
                }

            start_t = time.monotonic()
            while True:
                status_proc = command_runner(
                    ["kaggle", "kernels", "status", kn_slug],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                status_out = f"{status_proc.stdout}\n{status_proc.stderr}".strip()
                upper = status_out.upper()

                if status_proc.returncode != 0:
                    code, msg = classify_kaggle_failure(status_out, kaggle_key=kaggle_key)
                    _emit(status_callback, code, msg)
                    return {
                        "ok": False,
                        "reason_code": code,
                        "user_message": msg,
                        "raw_detail": redact_kaggle_secrets(status_out, kaggle_key=kaggle_key),
                        "clips": _list_existing_wan_clips(wan_dir),
                    }

                if "COMPLETE" in upper:
                    break

                if "ERROR" in upper or "CANCEL" in upper:
                    code, msg = classify_kaggle_failure(status_out, kaggle_key=kaggle_key)
                    _emit(status_callback, code, msg)
                    return {
                        "ok": False,
                        "reason_code": code,
                        "user_message": msg,
                        "raw_detail": redact_kaggle_secrets(status_out, kaggle_key=kaggle_key),
                        "clips": _list_existing_wan_clips(wan_dir),
                    }

                state_label = "RUNNING" if "RUNNING" in upper else "QUEUED"
                _emit(
                    status_callback,
                    "kaggle_running",
                    f"Running Wan 2.2 on Kaggle GPU (status: {state_label})...",
                )

                if time.monotonic() - start_t >= timeout_s:
                    raw = f"Kaggle Wan 2.2 timed out after {timeout_s:.0f}s (last status: {status_out})"
                    code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
                    _emit(status_callback, code, msg)
                    return {
                        "ok": False,
                        "reason_code": code,
                        "user_message": msg,
                        "raw_detail": redact_kaggle_secrets(raw, kaggle_key=kaggle_key),
                        "clips": _list_existing_wan_clips(wan_dir),
                    }

                if poll_interval_s > 0:
                    sleep_fn(poll_interval_s)

            dl_dir = tmp_root / "kernel_out"
            dl_dir.mkdir(parents=True, exist_ok=True)
            dl_proc = command_runner(
                ["kaggle", "kernels", "output", kn_slug, "-p", str(dl_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if dl_proc.returncode != 0:
                raw = f"{dl_proc.stdout}\n{dl_proc.stderr}".strip()
                code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
                _emit(status_callback, code, msg)
                return {
                    "ok": False,
                    "reason_code": code,
                    "user_message": msg,
                    "raw_detail": redact_kaggle_secrets(raw, kaggle_key=kaggle_key),
                    "clips": _list_existing_wan_clips(wan_dir),
                }

            for mp4 in sorted(dl_dir.rglob("*.mp4")):
                shutil.copy2(mp4, wan_dir / mp4.name)

            clips = _list_existing_wan_clips(wan_dir)
            if not clips:
                raw = "Kaggle kernel completed without producing any .mp4 clips."
                code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
                _emit(status_callback, code, msg)
                return {
                    "ok": False,
                    "reason_code": code,
                    "user_message": msg,
                    "raw_detail": raw,
                    "clips": [],
                }

            done_msg = f"Downloaded {len(clips)} Wan 2.2 clip(s) from Kaggle."
            _emit(status_callback, "kaggle_complete", done_msg)
            return {
                "ok": True,
                "reason_code": "ok",
                "user_message": done_msg,
                "raw_detail": "",
                "clips": clips,
            }
    except Exception as exc:  # noqa: BLE001
        raw = redact_kaggle_secrets(str(exc), kaggle_key=kaggle_key)
        code, msg = classify_kaggle_failure(raw, kaggle_key=kaggle_key)
        _emit(status_callback, code, msg)
        return {
            "ok": False,
            "reason_code": code,
            "user_message": msg,
            "raw_detail": raw,
            "clips": _list_existing_wan_clips(wan_dir),
        }
