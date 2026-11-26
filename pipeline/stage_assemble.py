"""Final Assembly stage: mix mastered audio, end card, subtitles, and 16:9 + 9:16 exports."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from pipeline.config import (
    FINAL_DIR,
    MUSIC_DIR,
    NARRATION_DIR,
    SHOTS_DIR,
    STORYBOARD_PATH,
    ensure_output_dirs,
)
from pipeline.logger import RunLogger
from pipeline.stage_music import FALLBACK_FILENAME, PLACEHOLDER_FILENAMES, find_selected_score
from pipeline.stage_narration import measure_wav
from pipeline.stage_radio_cut import (
    BREATH_GAP_S,
    _escape_ffmpeg_filter_path,
    write_srt_subtitles,
)
from pipeline.stage_shots import TARGET_FPS, get_video_duration_s
from pipeline.validate import validate_storyboard

END_CARD_DURATION_S = 3.0
AUDIO_SAMPLE_RATE = 48000
SHOT_04_EXTRA_HOLD_S = 5.0
SHOT_08_DURATION_S = 4.0
DISCLOSURE_LINE = "Made with AI: Gemini & FLUX"


def build_disclosure_line(
    storyboard: dict[str, Any],
    *,
    shots_dir: Path,
    music_wav: Path,
) -> str:
    """Build an accurate AI disclosure line reflecting the models actually used."""
    tools: list[str] = ["Gemini"]

    if any(
        "flux" in str(shot.get("image_model", "")).lower()
        for shot in storyboard.get("shots", [])
    ):
        tools.append("FLUX")

    used_wan = False
    for shot in storyboard.get("shots", []):
        meta_path = shots_dir / f"{shot['id']}.mp4.meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        extra = meta.get("extra", {})
        if (
            extra.get("motion_source") == "wan22"
            or extra.get("motion_mode") == "wan22_normalized"
        ):
            used_wan = True
            break
    if used_wan:
        tools.append("Wan 2.2")

    if (
        music_wav.name not in PLACEHOLDER_FILENAMES
        and not music_wav.name.startswith("score_cand_")
    ):
        tools.append("ACE-Step")

    tool_str = tools[0] if len(tools) == 1 else ", ".join(tools[:-1]) + f" & {tools[-1]}"
    return f"Made with AI: {tool_str}"


def _run_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr.strip()}"
        )
    return proc


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/SegoeUI.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_bold_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return _load_font(size)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: float,
) -> str:
    """Wrap text on word boundaries (with safe char fallback) so every line fits inside max_width."""
    wrapped_lines: list[str] = []
    for raw_line in text.strip().splitlines():
        words = raw_line.split()
        if not words:
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if draw.textlength(candidate, font=font) <= max_width:
                current = candidate
                continue
            if current:
                wrapped_lines.append(current)
                current = ""
            if draw.textlength(word, font=font) <= max_width:
                current = word
            else:
                chunk = ""
                for ch in word:
                    if chunk and draw.textlength(chunk + ch, font=font) > max_width:
                        wrapped_lines.append(chunk)
                        chunk = ch
                    else:
                        chunk += ch
                current = chunk
        if current:
            wrapped_lines.append(current)
    return "\n".join(wrapped_lines)


def render_end_card_png(
    output_path: Path,
    *,
    width: int,
    height: int,
    title: str,
    end_card_text: str,
    disclosure: str = DISCLOSURE_LINE,
) -> Path:
    """Render a crisp dark end-card PNG with wrapped title, closing message, and AI disclosure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color=(14, 14, 18))
    draw = ImageDraw.Draw(img)

    short_side = min(width, height)
    title_font = _load_bold_font(max(26, int(short_side * 0.050)))
    sub_font = _load_font(max(19, int(short_side * 0.029)))
    disc_font = _load_font(max(14, int(short_side * 0.020)))

    max_text_w = width * 0.84
    blocks: list[tuple[str, ImageFont.ImageFont | ImageFont.FreeTypeFont, tuple[int, int, int], int]] = []

    wrapped_title = _wrap_text_to_width(draw, title, title_font, max_text_w)
    if wrapped_title:
        blocks.append((wrapped_title, title_font, (245, 240, 232), max(8, int(short_side * 0.014))))
    wrapped_sub = _wrap_text_to_width(draw, end_card_text, sub_font, max_text_w) if end_card_text.strip() else ""
    if wrapped_sub:
        blocks.append((wrapped_sub, sub_font, (216, 210, 198), max(6, int(short_side * 0.012))))
    wrapped_disc = _wrap_text_to_width(draw, disclosure, disc_font, max_text_w) if disclosure.strip() else ""
    if wrapped_disc:
        blocks.append((wrapped_disc, disc_font, (154, 154, 166), max(4, int(short_side * 0.008))))

    block_heights: list[int] = []
    for text_block, font, _color, spacing in blocks:
        bbox = draw.multiline_textbbox((0, 0), text_block, font=font, spacing=spacing, align="center")
        block_heights.append(max(1, bbox[3] - bbox[1]))

    gap_title_sub = int(short_side * 0.044)
    gap_sub_disc = int(short_side * 0.062)
    gaps: list[int] = []
    if len(blocks) >= 2:
        gaps.append(gap_title_sub)
    if len(blocks) >= 3:
        gaps.append(gap_sub_disc)

    total_h = sum(block_heights) + sum(gaps)
    cursor_y = max(int(height * 0.08), (height - total_h) // 2)
    cx = width // 2

    for idx, (text_block, font, color, spacing) in enumerate(blocks):
        draw.multiline_text(
            (cx, cursor_y),
            text_block,
            fill=color,
            font=font,
            anchor="ma",
            align="center",
            spacing=spacing,
        )
        block_bottom = cursor_y + block_heights[idx]
        if idx == 0 and len(blocks) >= 2:
            rule_y = block_bottom + (gaps[0] // 2)
            rule_half = max(36, int(width * 0.08))
            draw.line(
                [(cx - rule_half, rule_y), (cx + rule_half, rule_y)],
                fill=(212, 163, 89),
                width=max(2, int(short_side * 0.0025)),
            )
        cursor_y = block_bottom + (gaps[idx] if idx < len(gaps) else 0)

    img.save(output_path, format="PNG")
    return output_path


def _resolve_music_file(music_dir: Path) -> Path:
    selected = find_selected_score(music_dir)
    if selected is not None:
        return selected
    fallback = music_dir / FALLBACK_FILENAME
    if fallback.is_file():
        return fallback
    drone = music_dir / "placeholder_drone.wav"
    if drone.is_file():
        return drone
    raise FileNotFoundError(
        f"No music file found in {music_dir}. Run pipeline.stage_music first."
    )


def _build_shot_timeline(
    storyboard: dict[str, Any],
    *,
    shots_dir: Path,
    narration_dir: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Build exact per-shot visual + narration + subtitle intervals."""
    timings_path = narration_dir / "timings.json"
    timings_map: dict[str, dict[str, Any]] = {}
    if timings_path.is_file():
        data = json.loads(timings_path.read_text(encoding="utf-8"))
        for entry in data.get("shots", []):
            if entry.get("shot_id"):
                timings_map[str(entry["shot_id"])] = entry

    timeline: list[dict[str, Any]] = []
    prelim: list[dict[str, Any]] = []
    video_cursor_s = 0.0
    for shot in storyboard["shots"]:
        shot_id = shot["id"]
        clip_path = shots_dir / f"{shot_id}.mp4"
        if not clip_path.is_file():
            raise FileNotFoundError(f"Missing shot clip: {clip_path}. Run pipeline.stage_shots first.")
        wav_path = narration_dir / f"{shot_id}.wav"
        if not wav_path.is_file() and shot_id in timings_map:
            wav_path = Path(timings_map[shot_id]["wav_path"])
        if not wav_path.is_file():
            raise FileNotFoundError(
                f"Missing narration WAV: {wav_path}. Run pipeline.stage_narration first."
            )

        raw_clip_dur = get_video_duration_s(clip_path)
        narr_dur, _, _, _ = measure_wav(wav_path)
        sb_dur = float(shot.get("duration_s") or 0.0)
        audio_slot_s = narr_dur + BREATH_GAP_S

        if shot_id == "shot_04":
            base_clip_s = round(audio_slot_s * TARGET_FPS) / float(TARGET_FPS)
            clip_dur = round(max(base_clip_s + SHOT_04_EXTRA_HOLD_S, sb_dur), 4)
        elif shot_id == "shot_08":
            clip_dur = SHOT_08_DURATION_S
        else:
            clip_dur = max(raw_clip_dur, sb_dur)

        prelim.append(
            {
                "shot_id": shot_id,
                "clip_path": clip_path,
                "wav_path": wav_path,
                "raw_clip_duration_s": raw_clip_dur,
                "clip_duration_s": clip_dur,
                "narration_duration_s": narr_dur,
                "base_audio_slot_s": audio_slot_s,
                "sb_dur": sb_dur,
                "narration_text": shot["narration_text"],
                "subtitle_en": shot["subtitle_en"],
            }
        )

    total_video_s = sum(p["clip_duration_s"] for p in prelim)
    total_base_audio_s = sum(p["base_audio_slot_s"] for p in prelim)
    align_per_shot = (
        any(p["sb_dur"] > 0.0 for p in prelim)
        and all(p["clip_duration_s"] >= p["narration_duration_s"] for p in prelim)
        and (total_video_s > total_base_audio_s + 6.0)
    )

    audio_cursor_s = 0.0
    for p in prelim:
        clip_dur = p["clip_duration_s"]
        narr_dur = p["narration_duration_s"]
        audio_slot_s = clip_dur if align_per_shot else p["base_audio_slot_s"]
        start_s = video_cursor_s if align_per_shot else audio_cursor_s

        timeline.append(
            {
                "shot_id": p["shot_id"],
                "clip_path": p["clip_path"],
                "wav_path": p["wav_path"],
                "raw_clip_duration_s": p["raw_clip_duration_s"],
                "clip_duration_s": clip_dur,
                "narration_duration_s": narr_dur,
                "audio_slot_duration_s": audio_slot_s,
                "video_start_s": video_cursor_s,
                "start_s": start_s,
                "end_s": start_s + narr_dur,
                "narration_text": p["narration_text"],
                "subtitle_en": p["subtitle_en"],
            }
        )
        video_cursor_s += clip_dur
        audio_cursor_s += audio_slot_s

    return timeline, video_cursor_s


def build_mastered_audio(
    timeline: list[dict[str, Any]],
    *,
    music_wav: Path,
    output_wav: Path,
    total_duration_s: float,
    breath_gap_s: float = BREATH_GAP_S,
) -> Path:
    """Concatenate narration with 0.35s breath gaps, duck music, fade out, and loudnorm."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["ffmpeg", "-y"]

    for item in timeline:
        cmd.extend(["-i", str(item["wav_path"])])
    music_idx = len(timeline)
    cmd.extend(["-stream_loop", "-1", "-i", str(music_wav)])

    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for idx, item in enumerate(timeline):
        # Loudness-normalize every individual voice clip and pad cleanly to audio_slot_duration_s.
        narr_dur = float(item["narration_duration_s"])
        slot_dur = float(item.get("audio_slot_duration_s") or (narr_dur + breath_gap_s))
        pad_s = max(breath_gap_s, slot_dur - narr_dur)
        filter_parts.append(
            f"[{idx}:a]aresample={AUDIO_SAMPLE_RATE},"
            f"aformat=sample_fmts=s16:channel_layouts=stereo,"
            f"loudnorm=I=-16:TP=-1.5:LRA=7,"
            f"aresample={AUDIO_SAMPLE_RATE},"
            f"apad=pad_dur={pad_s:.3f},"
            f"atrim=duration={slot_dur:.3f},asetpts=PTS-STARTPTS[n{idx}]"
        )
        concat_labels.append(f"[n{idx}]")

    n_shots = len(timeline)
    fade_out_dur = min(2.5, max(0.5, total_duration_s * 0.25))
    fade_out_start = max(0.0, total_duration_s - fade_out_dur)

    filter_parts.append(
        f"{''.join(concat_labels)}concat=n={n_shots}:v=0:a=1,"
        f"apad=whole_dur={total_duration_s:.3f},"
        f"atrim=duration={total_duration_s:.3f},asetpts=PTS-STARTPTS,"
        f"loudnorm=I=-16:TP=-1.5:LRA=7,"
        f"aresample={AUDIO_SAMPLE_RATE},"
        f"asplit=2[narr_mix][narr_sc]"
    )
    filter_parts.append(
        f"[{music_idx}:a]aresample={AUDIO_SAMPLE_RATE},"
        f"aformat=sample_fmts=s16:channel_layouts=stereo,"
        f"atrim=duration={total_duration_s:.3f},asetpts=PTS-STARTPTS,"
        "loudnorm=I=-21:TP=-3.0:LRA=9,"
        f"aresample={AUDIO_SAMPLE_RATE},"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_out_dur:.3f}[mus]"
    )
    filter_parts.append(
        "[mus][narr_sc]sidechaincompress=threshold=0.020:ratio=3.2:attack=45:release=350[ducked]"
    )
    filter_parts.append(
        "[ducked][narr_mix]amix=inputs=2:duration=first:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"atrim=duration={total_duration_s:.3f},asetpts=PTS-STARTPTS[aout]"
    )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-ac",
            "2",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    _run_ffmpeg(cmd)
    return output_wav


def export_aspect_film(
    timeline: list[dict[str, Any]],
    *,
    master_audio_wav: Path,
    end_card_png: Path,
    srt_path: Path,
    output_mp4: Path,
    width: int,
    height: int,
    total_duration_s: float,
    end_card_duration_s: float = END_CARD_DURATION_S,
    margin_v: int = 48,
    font_size: int = 24,
) -> Path:
    """Assemble and encode a final film export at target aspect ratio with end card and subtitles."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = ["ffmpeg", "-y"]

    for item in timeline:
        cmd.extend(["-i", str(item["clip_path"])])
    end_idx = len(timeline)
    cmd.extend(["-loop", "1", "-t", f"{end_card_duration_s:.3f}", "-i", str(end_card_png)])
    audio_idx = end_idx + 1
    cmd.extend(["-i", str(master_audio_wav)])

    filter_parts: list[str] = []
    v_labels: list[str] = []
    for idx, item in enumerate(timeline):
        raw_dur = float(item.get("raw_clip_duration_s") or 0.0)
        if raw_dur <= 0.0:
            raw_dur = get_video_duration_s(item["clip_path"])
        clip_dur = float(item.get("clip_duration_s") or raw_dur)
        fade_filter = ""
        if clip_dur > 0.08:
            fade_d = min(0.20, clip_dur * 0.25)
            fade_out_st = max(0.0, clip_dur - fade_d)
            fade_filter = f",fade=t=in:st=0:d={fade_d:.3f},fade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"

        if clip_dur > raw_dur + 0.05:
            ping_dur = max(0.1, 2.0 * raw_dur)
            pts_scale = max(1.0, (clip_dur + 0.05) / ping_dur)
            filter_parts.append(
                f"[{idx}:v]fps={TARGET_FPS},split=2[fwd_{idx}][rev_{idx}];"
                f"[rev_{idx}]reverse[r_{idx}];"
                f"[fwd_{idx}][r_{idx}]concat=n=2:v=1:a=0,"
                f"setpts={pts_scale:.4f}*PTS,fps={TARGET_FPS},"
                f"trim=duration={clip_dur:.3f},setpts=PTS-STARTPTS,setsar=1[src_{idx}]"
            )
            src_label = f"[src_{idx}]"
        else:
            src_label = f"[{idx}:v]fps={TARGET_FPS},trim=duration={clip_dur:.3f},setpts=PTS-STARTPTS,setsar=1"

        if width > height:
            if src_label.startswith("[src_"):
                prep = f"{src_label}format=yuv420p,split=2[bg_src_{idx}][fg_src_{idx}];"
            else:
                prep = f"{src_label},format=yuv420p,split=2[bg_src_{idx}][fg_src_{idx}];"
            filter_parts.append(
                f"{prep}"
                f"[bg_src_{idx}]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}:x='(iw-ow)/2':y='(ih-oh)/2',"
                f"boxblur=20:10,eq=brightness=-0.18:saturation=0.85,setsar=1[bg_{idx}];"
                f"[fg_src_{idx}]scale={width}:{height}:force_original_aspect_ratio=decrease,setsar=1[fg_{idx}];"
                f"[bg_{idx}][fg_{idx}]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p{fade_filter}[v{idx}]"
            )
        else:
            sep = "" if src_label.startswith("[src_") else ","
            filter_parts.append(
                f"{src_label}{sep}"
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height}:x='(iw-ow)/2':y='max(0,(ih-oh)*0.22)',"
                f"setsar=1,format=yuv420p{fade_filter}[v{idx}]"
            )
        v_labels.append(f"[v{idx}]")

    filter_parts.append(
        f"[{end_idx}:v]fps={TARGET_FPS},"
        f"scale={width}:{height},setsar=1,format=yuv420p,"
        "fade=t=in:st=0:d=0.5[vend]"
    )
    v_labels.append("[vend]")

    n_video_segments = len(v_labels)
    concat_expr = f"{''.join(v_labels)}concat=n={n_video_segments}:v=1:a=0"

    has_subtitles = srt_path.is_file() and bool(srt_path.read_text(encoding="utf-8").strip())
    if has_subtitles:
        escaped_srt = _escape_ffmpeg_filter_path(srt_path)
        concat_expr += (
            f",subtitles='{escaped_srt}':"
            f"force_style='FontName=Segoe UI,FontSize={font_size},PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H00000000,BorderStyle=1,Outline=1.2,Shadow=0,"
            f"Alignment=2,MarginL=16,MarginR=16,MarginV={margin_v}'"
        )
    concat_expr += "[vout]"
    filter_parts.append(concat_expr)

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-map",
            f"{audio_idx}:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(TARGET_FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{total_duration_s:.3f}",
            str(output_mp4),
        ]
    )
    _run_ffmpeg(cmd)
    return output_mp4


def run_assemble_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    narration_dir: Path | str = NARRATION_DIR,
    shots_dir: Path | str = SHOTS_DIR,
    music_dir: Path | str = MUSIC_DIR,
    final_dir: Path | str = FINAL_DIR,
    logger: RunLogger | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Assemble final 16:9 and 9:16 master films with mastered audio, subtitles, and end card."""
    ensure_output_dirs()
    storyboard = (
        validate_storyboard(storyboard_path)
        if validate
        else json.loads(Path(storyboard_path).read_text(encoding="utf-8"))
    )
    narr_dir = Path(narration_dir)
    s_dir = Path(shots_dir)
    m_dir = Path(music_dir)
    out_final = Path(final_dir)
    out_final.mkdir(parents=True, exist_ok=True)
    run_logger = logger or RunLogger()

    t0 = time.perf_counter()
    try:
        timeline, shots_total_s = _build_shot_timeline(
            storyboard,
            shots_dir=s_dir,
            narration_dir=narr_dir,
        )
        total_film_s = shots_total_s + END_CARD_DURATION_S
        music_wav = _resolve_music_file(m_dir)

        srt_path = out_final / "subtitles.srt"
        write_srt_subtitles(timeline, srt_path)

        master_audio_wav = out_final / "master_audio.wav"
        build_mastered_audio(
            timeline,
            music_wav=music_wav,
            output_wav=master_audio_wav,
            total_duration_s=total_film_s,
        )

        project = storyboard["project"]
        disclosure_line = build_disclosure_line(
            storyboard,
            shots_dir=s_dir,
            music_wav=music_wav,
        )
        end_card_16x9 = out_final / "_end_card_16x9.png"
        end_card_9x16 = out_final / "_end_card_9x16.png"
        render_end_card_png(
            end_card_16x9,
            width=1920,
            height=1080,
            title=project["title"],
            end_card_text=project["end_card_text"],
            disclosure=disclosure_line,
        )
        render_end_card_png(
            end_card_9x16,
            width=1080,
            height=1920,
            title=project["title"],
            end_card_text=project["end_card_text"],
            disclosure=disclosure_line,
        )

        film_16x9 = out_final / "film_16x9.mp4"
        export_aspect_film(
            timeline,
            master_audio_wav=master_audio_wav,
            end_card_png=end_card_16x9,
            srt_path=srt_path,
            output_mp4=film_16x9,
            width=1920,
            height=1080,
            total_duration_s=total_film_s,
            margin_v=18,
            font_size=12,
        )

        film_9x16 = out_final / "film_9x16.mp4"
        export_aspect_film(
            timeline,
            master_audio_wav=master_audio_wav,
            end_card_png=end_card_9x16,
            srt_path=srt_path,
            output_mp4=film_9x16,
            width=1080,
            height=1920,
            total_duration_s=total_film_s,
            margin_v=26,
            font_size=7,
        )

        latency_s = time.perf_counter() - t0
        sizes = {
            "film_16x9_bytes": film_16x9.stat().st_size,
            "film_9x16_bytes": film_9x16.stat().st_size,
            "subtitles_bytes": srt_path.stat().st_size,
        }
        run_logger.log(
            stage="assemble",
            shot_id="__all__",
            model="ffmpeg",
            params={
                "total_duration_s": round(total_film_s, 3),
                "music": music_wav.name,
                "disclosure": disclosure_line,
                **sizes,
            },
            latency_s=latency_s,
            cache_hit=False,
            status="ok",
        )
        return {
            "subtitles_srt": srt_path,
            "master_audio_wav": master_audio_wav,
            "film_16x9": film_16x9,
            "film_9x16": film_9x16,
            "total_duration_s": total_film_s,
            "disclosure": disclosure_line,
            "sizes": sizes,
        }
    except Exception as exc:  # noqa: BLE001
        run_logger.log(
            stage="assemble",
            shot_id="__all__",
            model="ffmpeg",
            params={},
            latency_s=time.perf_counter() - t0,
            cache_hit=False,
            status="error",
            error=str(exc),
        )
        raise


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_assemble [storyboard.json]`."""
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else STORYBOARD_PATH
    summary = run_assemble_stage(target)
    print(
        f"Assembly complete ({summary['total_duration_s']:.2f}s): "
        f"16:9={summary['film_16x9'].as_posix()} ({summary['sizes']['film_16x9_bytes']} B), "
        f"9:16={summary['film_9x16'].as_posix()} ({summary['sizes']['film_9x16_bytes']} B)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())