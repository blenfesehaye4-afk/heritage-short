"""Self-contained Kaggle 2x T4 GPU runner for Wan 2.2 TI2V-5B image-to-video drafting.

Paste into a Kaggle notebook cell (GPU T4 x2) with project files mounted or cloned.
Reads storyboard.json + outputs/keyframes/{shot_id}.png and writes:
  - outputs/shots_wan/{shot_id}.mp4 (480p @ 24 fps)
  - outputs/shots_wan/kaggle_runs.jsonl (latency_s + gpu_minutes per shot)
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

from PIL import Image
import torch

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
DRAFT_WIDTH = 832
DRAFT_HEIGHT = 480
DRAFT_FPS = 24
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 5.0

def _resolve_input_paths() -> tuple[Path, Path]:
    """Resolve storyboard.json and keyframes directory locally or under /kaggle/input/*/."""
    local_sb = Path(".") / "storyboard.json"
    if local_sb.is_file():
        return local_sb, Path(".") / "outputs" / "keyframes"

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for candidate in sorted(kaggle_input.glob("*/storyboard.json")):
            return candidate, candidate.parent / "outputs" / "keyframes"

    return local_sb, Path(".") / "outputs" / "keyframes"


PROJECT_ROOT = Path(".")
STORYBOARD_PATH, KEYFRAMES_DIR = _resolve_input_paths()
SHOTS_WAN_DIR = PROJECT_ROOT / "outputs" / "shots_wan"
KAGGLE_LOG_PATH = SHOTS_WAN_DIR / "kaggle_runs.jsonl"


def _append_log(record: dict[str, Any]) -> None:
    KAGGLE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with KAGGLE_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _fit_image_for_wan(image_path: Path, width: int, height: int) -> Image.Image:
    """Center-crop/resize a 1024x1024 keyframe cleanly to 480p draft resolution."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        src_w, src_h = rgb.size
        target_ratio = width / float(height)
        src_ratio = src_w / float(src_h)

        if src_ratio > target_ratio:
            new_w = int(round(src_h * target_ratio))
            left = (src_w - new_w) // 2
            rgb = rgb.crop((left, 0, left + new_w, src_h))
        elif src_ratio < target_ratio:
            new_h = int(round(src_w / target_ratio))
            top = (src_h - new_h) // 2
            rgb = rgb.crop((0, top, src_w, top + new_h))

        return rgb.resize((width, height), Image.Resampling.LANCZOS)


def _aligned_num_frames(duration_s: float, fps: int = DRAFT_FPS) -> int:
    """Wan 2.2 requires num_frames = 4*k + 1 (clamped to safe 16 GB T4 draft bounds)."""
    raw = max(17, min(int(round(duration_s * fps)), 121))
    k = max(4, round((raw - 1) / 4))
    return 4 * k + 1


def load_wan_pipeline():
    """Load Wan 2.2 TI2V-5B in fp16 with CPU offload for 16 GB T4 VRAM safety."""
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID,
        vae=vae,
        torch_dtype=torch.float16,
    )
    # Essential for 16 GB T4 VRAM safety; uses CPU RAM offload across layers.
    pipe.enable_model_cpu_offload()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    return pipe


def run_wan_batch() -> None:
    from diffusers.utils import export_to_video

    storyboard = json.loads(STORYBOARD_PATH.read_text(encoding="utf-8"))
    style_block = storyboard["project"]["style_block"]
    SHOTS_WAN_DIR.mkdir(parents=True, exist_ok=True)

    pending_shots = [
        shot
        for shot in storyboard["shots"]
        if not (SHOTS_WAN_DIR / f"{shot['id']}.mp4").is_file()
    ]
    if not pending_shots:
        print("All shots already exist in outputs/shots_wan/; nothing to generate.")
        return

    pipe = load_wan_pipeline()

    for shot in storyboard["shots"]:
        shot_id = shot["id"]
        out_mp4 = SHOTS_WAN_DIR / f"{shot_id}.mp4"
        if out_mp4.is_file():
            print(f"[skip] {shot_id}: {out_mp4} already exists.")
            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "shots_wan",
                    "shot_id": shot_id,
                    "model": MODEL_ID,
                    "params": {"width": DRAFT_WIDTH, "height": DRAFT_HEIGHT, "fps": DRAFT_FPS},
                    "seed": int(shot["seed"]),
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

        kf_path = KEYFRAMES_DIR / f"{shot_id}.png"
        if not kf_path.is_file():
            raise FileNotFoundError(f"Missing keyframe for {shot_id}: {kf_path}")

        num_frames = _aligned_num_frames(float(shot["duration_s"]) + 0.5, fps=DRAFT_FPS)
        prompt = f"{shot['motion_prompt'].strip()} {style_block.strip()}"
        init_image = _fit_image_for_wan(kf_path, DRAFT_WIDTH, DRAFT_HEIGHT)
        generator = torch.Generator(device="cpu").manual_seed(int(shot["seed"]))

        t0 = time.perf_counter()
        try:
            result = pipe(
                image=init_image,
                prompt=prompt,
                negative_prompt="blurry, distorted faces, jitter, flicker, watermark, text",
                width=DRAFT_WIDTH,
                height=DRAFT_HEIGHT,
                num_frames=num_frames,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
                generator=generator,
            )
            frames = result.frames[0]
            export_to_video(frames, str(out_mp4), fps=DRAFT_FPS)
            latency_s = time.perf_counter() - t0
            gpu_minutes = latency_s / 60.0

            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "shots_wan",
                    "shot_id": shot_id,
                    "model": MODEL_ID,
                    "params": {
                        "width": DRAFT_WIDTH,
                        "height": DRAFT_HEIGHT,
                        "fps": DRAFT_FPS,
                        "num_frames": num_frames,
                        "steps": NUM_INFERENCE_STEPS,
                    },
                    "seed": int(shot["seed"]),
                    "latency_s": round(latency_s, 4),
                    "gpu_minutes": round(gpu_minutes, 6),
                    "est_cost_usd": 0.0,
                    "key_slot": None,
                    "cache_hit": False,
                    "status": "ok",
                    "error": None,
                }
            )
            print(f"[ok] {shot_id} -> {out_mp4} ({latency_s:.1f}s / {gpu_minutes:.2f} GPU min)")
        except Exception as exc:  # noqa: BLE001
            latency_s = time.perf_counter() - t0
            _append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "stage": "shots_wan",
                    "shot_id": shot_id,
                    "model": MODEL_ID,
                    "params": {"width": DRAFT_WIDTH, "height": DRAFT_HEIGHT, "fps": DRAFT_FPS},
                    "seed": int(shot["seed"]),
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
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    run_wan_batch()
