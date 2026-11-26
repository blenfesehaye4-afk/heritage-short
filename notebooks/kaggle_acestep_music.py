"""Self-contained Kaggle GPU runner for ACE-Step 1.5 music candidate generation.

Paste into a Kaggle notebook cell (GPU T4) with storyboard.json available.
Uses https://github.com/ACE-Step/ACE-Step-1.5 to generate 3 candidates:
  - outputs/music/score_cand_1.wav
  - outputs/music/score_cand_2.wav
  - outputs/music/score_cand_3.wav
  - outputs/music/kaggle_music_runs.jsonl
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ACESTEP_REPO_URL = "https://github.com/ACE-Step/ACE-Step-1.5.git"
ACESTEP_DIR = Path("/kaggle/working/ACE-Step-1.5")
PROJECT_ROOT = Path(".")
STORYBOARD_PATH = PROJECT_ROOT / "storyboard.json"
MUSIC_DIR = PROJECT_ROOT / "outputs" / "music"
KAGGLE_MUSIC_LOG_PATH = MUSIC_DIR / "kaggle_music_runs.jsonl"
MODEL_ID = "ACE-Step/Ace-Step1.5"


def _append_log(record: dict[str, Any]) -> None:
    KAGGLE_MUSIC_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with KAGGLE_MUSIC_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def ensure_acestep_installed() -> Path:
    """Clone and install ACE-Step 1.5 into the Kaggle environment if needed."""
    if not ACESTEP_DIR.is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", ACESTEP_REPO_URL, str(ACESTEP_DIR)],
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-e", str(ACESTEP_DIR)],
            check=True,
        )
    if str(ACESTEP_DIR) not in sys.path:
        sys.path.insert(0, str(ACESTEP_DIR))
    return ACESTEP_DIR


def _generate_candidate(
    *,
    acestep_dir: Path,
    caption: str,
    bpm: float,
    key: str,
    duration_s: float,
    instrumental: bool,
    seed: int,
    output_wav: Path,
) -> None:
    """Run ACE-Step 1.5 inference for a single candidate seed and save WAV."""
    tmp_out = output_wav.parent / f"_tmp_seed_{seed}"
    tmp_out.mkdir(parents=True, exist_ok=True)

    prompt = f"{caption.strip()}, {int(round(bpm))} BPM, {key}"
    lyrics = "[Instrumental]" if instrumental else ""

    # Support ACE-Step 1.5 Python API or CLI entrypoint cleanly.
    try:
        from acestep.handler import AceStepHandler  # type: ignore[import-not-found]
        from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore[import-not-found]

        dit_handler = AceStepHandler()
        dit_handler.initialize_service(
            project_root=str(acestep_dir),
            config_path="acestep-v15-turbo",
            device="cuda",
        )
        params = GenerationParams(
            task_type="text2music",
            caption=prompt,
            lyrics=lyrics,
            instrumental=instrumental,
            bpm=int(round(bpm)),
            keyscale=key,
            duration=float(duration_s),
            seed=int(seed),
        )
        cfg = GenerationConfig(batch_size=1, audio_format="wav")
        result = generate_music(dit_handler, None, params, cfg, save_dir=str(tmp_out))
        generated = sorted(tmp_out.rglob("*.wav"))
        if not generated:
            audios = getattr(result, "audios", None) or []
            if audios and isinstance(audios[0], dict) and audios[0].get("path"):
                generated = [Path(audios[0]["path"])]
        if not generated:
            raise RuntimeError("ACE-Step 1.5 produced no WAV output.")
        shutil.copy2(generated[0], output_wav)
    except ImportError:
        cli_script = acestep_dir / "infer.py"
        if not cli_script.is_file():
            raise RuntimeError(
                f"Could not import acestep.inference or locate {cli_script}."
            )
        cmd = [
            sys.executable,
            str(cli_script),
            "--prompt",
            prompt,
            "--lyrics",
            lyrics,
            "--duration",
            str(float(duration_s)),
            "--seed",
            str(int(seed)),
            "--output_dir",
            str(tmp_out),
        ]
        subprocess.run(cmd, cwd=str(acestep_dir), check=True)
        generated = sorted(tmp_out.rglob("*.wav"))
        if not generated:
            raise RuntimeError(f"ACE-Step CLI produced no WAV output in {tmp_out}")
        shutil.copy2(generated[0], output_wav)
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)


def run_acestep_candidates() -> None:
    storyboard = json.loads(STORYBOARD_PATH.read_text(encoding="utf-8"))
    music = storyboard["music"]
    seeds = [int(s) for s in music["candidates_seeds"]][:3]
    while len(seeds) < 3:
        seeds.append((seeds[-1] + 101) if seeds else 101)

    MUSIC_DIR.mkdir(parents=True, exist_ok=True)
    acestep_dir = ensure_acestep_installed()

    for idx, seed in enumerate(seeds, start=1):
        out_wav = MUSIC_DIR / f"score_cand_{idx}.wav"
        cand_id = f"score_cand_{idx}"
        if out_wav.is_file():
            print(f"[skip] {out_wav} already exists.")
            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "music_kaggle",
                    "shot_id": cand_id,
                    "model": MODEL_ID,
                    "params": {
                        "bpm": music["bpm"],
                        "key": music["key"],
                        "duration_s": music["duration_s"],
                        "instrumental": music["instrumental"],
                    },
                    "seed": seed,
                    "latency_s": 0.0,
                    "gpu_minutes": 0.0,
                    "est_cost_usd": 0.0,
                    "key_slot": None,
                    "cache_hit": True,
                    "status": "ok",
                    "error": None,
                }
            )
            continue

        t0 = time.perf_counter()
        try:
            _generate_candidate(
                acestep_dir=acestep_dir,
                caption=music["caption"],
                bpm=float(music["bpm"]),
                key=str(music["key"]),
                duration_s=float(music["duration_s"]),
                instrumental=bool(music["instrumental"]),
                seed=seed,
                output_wav=out_wav,
            )
            latency_s = time.perf_counter() - t0
            gpu_minutes = latency_s / 60.0
            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "music_kaggle",
                    "shot_id": cand_id,
                    "model": MODEL_ID,
                    "params": {
                        "bpm": music["bpm"],
                        "key": music["key"],
                        "duration_s": music["duration_s"],
                        "instrumental": music["instrumental"],
                    },
                    "seed": seed,
                    "latency_s": round(latency_s, 4),
                    "gpu_minutes": round(gpu_minutes, 6),
                    "est_cost_usd": 0.0,
                    "key_slot": None,
                    "cache_hit": False,
                    "status": "ok",
                    "error": None,
                }
            )
            print(f"[ok] {cand_id} -> {out_wav} ({latency_s:.1f}s / {gpu_minutes:.2f} GPU min)")
        except Exception as exc:  # noqa: BLE001
            latency_s = time.perf_counter() - t0
            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "music_kaggle",
                    "shot_id": cand_id,
                    "model": MODEL_ID,
                    "params": {
                        "bpm": music["bpm"],
                        "key": music["key"],
                        "duration_s": music["duration_s"],
                    },
                    "seed": seed,
                    "latency_s": round(latency_s, 4),
                    "gpu_minutes": round(latency_s / 60.0, 6),
                    "est_cost_usd": 0.0,
                    "key_slot": None,
                    "cache_hit": False,
                    "status": "error",
                    "error": str(exc),
                }
            )
            raise


if __name__ == "__main__":
    run_acestep_candidates()
