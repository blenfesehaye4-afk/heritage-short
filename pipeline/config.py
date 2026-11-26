"""Configuration and canonical output paths for The Heritage Short pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env from project root without overriding existing process environment variables.
load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

CLOUDFLARE_ACCOUNT_ID: str = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN: str = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()

DEFAULT_KAGGLE_KERNEL_SLUG: str = "bellyfy/heritage-short-wan-2-2-i2v"
KAGGLE_KERNEL_SLUG: str = (
    os.environ.get("KAGGLE_KERNEL_SLUG", "").strip() or DEFAULT_KAGGLE_KERNEL_SLUG
)


def get_cloudflare_credentials() -> tuple[str, str]:
    """Return (account_id, api_token) from environment loaded via python-dotenv."""
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip() or CLOUDFLARE_ACCOUNT_ID
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip() or CLOUDFLARE_API_TOKEN
    if not account_id or not api_token:
        raise ValueError(
            "Cloudflare credentials missing. Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."
        )
    return account_id, api_token

SCHEMA_PATH: Path = ROOT_DIR / "schema" / "storyboard.schema.json"
STORYBOARD_PATH: Path = ROOT_DIR / "storyboard.json"
RUNS_LOG_PATH: Path = ROOT_DIR / "runs.jsonl"

OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
NARRATION_DIR: Path = OUTPUTS_DIR / "narration"
REFS_DIR: Path = OUTPUTS_DIR / "refs"
KEYFRAMES_DIR: Path = OUTPUTS_DIR / "keyframes"
SHOTS_WAN_DIR: Path = OUTPUTS_DIR / "shots_wan"
SHOTS_DIR: Path = OUTPUTS_DIR / "shots"
MUSIC_DIR: Path = OUTPUTS_DIR / "music"
FINAL_DIR: Path = OUTPUTS_DIR / "final"

OUTPUT_PATHS: dict[str, Path] = {
    "narration": NARRATION_DIR,
    "refs": REFS_DIR,
    "keyframes": KEYFRAMES_DIR,
    "shots_wan": SHOTS_WAN_DIR,
    "shots": SHOTS_DIR,
    "music": MUSIC_DIR,
    "final": FINAL_DIR,
}


def ensure_output_dirs(base_dir: Path | None = None) -> dict[str, Path]:
    """Create all pipeline output directories and return their mapping."""
    if base_dir is None:
        paths = OUTPUT_PATHS
    else:
        outputs = base_dir / "outputs"
        paths = {name: outputs / name for name in OUTPUT_PATHS}

    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
    return paths
