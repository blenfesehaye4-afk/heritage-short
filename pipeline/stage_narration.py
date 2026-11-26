"""Narration stage: synthesize per-shot Amharic TTS audio via Gemini 3.8 TTS."""

from __future__ import annotations

from array import array
import asyncio
import base64
from dataclasses import dataclass
import importlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Callable
import wave

from google import genai
from google.genai import types

from pipeline.cache import StageCache
from pipeline.config import NARRATION_DIR, STORYBOARD_PATH, ensure_output_dirs
from pipeline.key_pool import ApiKeyPool, QuotaExhaustedError, is_quota_error, is_transient_server_error
from pipeline.logger import RunLogger
from pipeline.validate import validate_storyboard

PRIMARY_TTS_MODEL = "gemini-3.8-flash-tts"
FALLBACK_TTS_MODEL = "gemini-3.8-flash-lite-tts"

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHANNELS = 1
DEFAULT_SAMPLE_WIDTH = 2  # 16-bit signed PCM
DEFAULT_TTS_SEED = 4242
DEFAULT_TTS_TEMPERATURE = 0.25
TARGET_VOICE_RMS_DBFS = -18.0

_RATE_RE = re.compile(r"rate=(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ShotNarrationResult:
    """Result for a single shot's narration synthesis."""

    shot_id: str
    wav_path: Path
    duration_s: float
    sample_rate: int
    channels: int
    sample_width: int
    model: str
    key_slot: int | None
    cache_hit: bool
    latency_s: float


def parse_sample_rate(mime_type: str | None, default: int = DEFAULT_SAMPLE_RATE) -> int:
    """Extract sample rate from a MIME type such as 'audio/L16;codec=pcm;rate=24000'."""
    if not mime_type:
        return default
    match = _RATE_RE.search(mime_type)
    if match:
        return int(match.group(1))
    return default


def is_wav_bytes(data: bytes) -> bool:
    """Return True if data starts with a valid RIFF/WAVE header."""
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def pcm_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    sample_width: int = DEFAULT_SAMPLE_WIDTH,
) -> bytes:
    """Wrap raw signed little-endian PCM bytes in a standard RIFF/WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def ensure_wav_bytes(
    audio_bytes: bytes,
    mime_type: str | None = None,
    *,
    default_sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    sample_width: int = DEFAULT_SAMPLE_WIDTH,
) -> bytes:
    """Return valid WAV bytes whether the input is already WAV or raw 24 kHz PCM."""
    if is_wav_bytes(audio_bytes):
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            wf.getnframes()
        return audio_bytes

    rate = parse_sample_rate(mime_type, default=default_sample_rate)
    return pcm_to_wav_bytes(
        audio_bytes,
        sample_rate=rate,
        channels=channels,
        sample_width=sample_width,
    )


def measure_wav(wav_path: Path | str) -> tuple[float, int, int, int]:
    """Measure exact duration and format of a WAV file via Python's built-in wave module."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
    duration = frames / float(rate) if rate > 0 else 0.0
    return duration, rate, channels, width


def normalize_wav_loudness(
    wav_bytes: bytes,
    *,
    target_dbfs: float = TARGET_VOICE_RMS_DBFS,
    max_peak_ratio: float = 0.92,
    max_gain: float = 24.0,
) -> bytes:
    """Normalize 16-bit PCM WAV bytes to a consistent RMS level without clipping or altering duration."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    if width != 2 or not raw_frames:
        return wav_bytes

    samples = array("h")
    samples.frombytes(raw_frames)
    if sys.byteorder == "big":
        samples.byteswap()

    n = len(samples)
    if n == 0:
        return wav_bytes

    sum_sq = sum(s * s for s in samples)
    rms = math.sqrt(sum_sq / float(n))
    if rms <= 1e-6:
        return wav_bytes

    peak = max(abs(s) for s in samples)
    target_rms = 32768.0 * (10.0 ** (target_dbfs / 20.0))
    gain = min(target_rms / rms, max_gain)
    if peak > 0:
        gain = min(gain, (32767.0 * max_peak_ratio) / float(peak))

    if abs(gain - 1.0) < 0.02:
        return wav_bytes

    scaled = array("h", (max(-32768, min(32767, int(round(s * gain)))) for s in samples))
    if sys.byteorder == "big":
        scaled.byteswap()

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(scaled.tobytes())
    return out_buf.getvalue()


AMHARIC_LOCK_INSTRUCTION = (
    "Read the following text verbatim in clear, natural standard Addis Ababa Amharic (አማርኛ) "
    "with warm storytelling pacing. Maintain consistent Amharic pronunciation and intonation "
    "throughout; do NOT switch to Tigrigna or Eritrean/Tigrayan accent. Text:"
)

AMHARIC_TONE_DIRECTION = (
    "Maintain a calm, warm storytelling pace with consistent pitch, steady timbre, and even cadence across all lines."
)


def _is_amharic_language(language: str) -> bool:
    norm = (language or "").strip().lower()
    return (
        norm in {"am", "amh", "amharic", "አማርኛ", "amharic (አማርኛ)"}
        or norm.startswith("amh")
        or "አማርኛ" in norm
    )


def build_language_lock_instruction(language: str) -> str:
    """Return an explicit TTS language-lock instruction based on the storyboard language."""
    norm = (language or "").strip().lower()
    if not norm:
        return ""
    if norm in {"ti", "tir", "tigrigna", "tigrinya", "tigrigna (ትግርኛ)"} or norm.startswith("tig"):
        return (
            "Speak strictly in Tigrigna (ትግርኛ) with authentic Tigrigna pronunciation and cadence. "
            "Do NOT switch to Amharic. Read the following line verbatim:"
        )
    if _is_amharic_language(norm):
        return AMHARIC_LOCK_INSTRUCTION
    if norm in {"en", "eng", "english"} or norm.startswith("eng"):
        return (
            "Speak strictly in clear, natural English with warm storytelling pronunciation and cadence. "
            "Do NOT switch to another language. Read the following line verbatim:"
        )
    return (
        f"Speak strictly in {language.strip()} with authentic native pronunciation and cadence. "
        "Read the following line verbatim:"
    )


def build_combined_style(style: str, pacing: str, *, language: str = "") -> str:
    """Combine language-lock cue, narrator style, pacing, and tone consistency into SpeechMetadata.style."""
    lang_cue = build_language_lock_instruction(language)
    tone_cue = AMHARIC_TONE_DIRECTION if _is_amharic_language(language) else ""
    parts = [p.strip() for p in (lang_cue, style, pacing, tone_cue) if p and p.strip()]
    return " ".join(parts)


def build_tts_request(
    *,
    narration_text: str,
    voice: str,
    style: str,
    pacing: str,
    language: str = "",
    seed: int = DEFAULT_TTS_SEED,
    temperature: float = DEFAULT_TTS_TEMPERATURE,
) -> tuple[list[types.Content], types.GenerateContentConfig]:
    """Build Gemini TTS contents and config with verbatim text, locked voice, seed, and speech_metadata."""
    combined_style = build_combined_style(style, pacing, language=language)
    speech_meta = types.SpeechMetadata(style=combined_style) if combined_style else None

    # CRITICAL: narration_text is passed verbatim so the TTS model never reads instructions aloud.
    part = types.Part(text=narration_text, speech_metadata=speech_meta)
    contents = [types.Content(role="user", parts=[part])]

    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        temperature=float(temperature),
        seed=int(seed),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    return contents, config


def extract_audio_from_response(response: Any) -> tuple[bytes, str | None]:
    """Extract inline audio bytes and MIME type from a Gemini generate_content response."""
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is None:
                continue
            raw_data = getattr(inline_data, "data", None)
            mime_type = getattr(inline_data, "mime_type", None)
            if isinstance(raw_data, bytes) and raw_data:
                return raw_data, mime_type
            if isinstance(raw_data, str) and raw_data:
                return base64.b64decode(raw_data), mime_type

    raise RuntimeError("Gemini TTS response did not contain inline audio data.")


def default_client_factory(api_key: str) -> genai.Client:
    """Construct a Google GenAI client configured with v1beta for TTS speech_metadata."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def synthesize_tts_audio(
    *,
    narration_text: str,
    voice: str,
    style: str,
    pacing: str,
    key_pool: ApiKeyPool,
    language: str = "",
    seed: int = DEFAULT_TTS_SEED,
    temperature: float = DEFAULT_TTS_TEMPERATURE,
    client_factory: Callable[[str], Any] = default_client_factory,
    primary_model: str = PRIMARY_TTS_MODEL,
    fallback_model: str = FALLBACK_TTS_MODEL,
) -> tuple[bytes, str, int]:
    """Synthesize verbatim text to loudness-normalized WAV bytes with quota failover."""
    contents, config = build_tts_request(
        narration_text=narration_text,
        voice=voice,
        style=style,
        pacing=pacing,
        language=language,
        seed=seed,
        temperature=temperature,
    )

    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_quota_exc: BaseException | None = None
    for idx, model_name in enumerate(models_to_try):
        try:
            def _call(api_key: str, m: str = model_name) -> tuple[bytes, str | None]:
                client = client_factory(api_key)
                response = client.models.generate_content(
                    model=m,
                    contents=contents,
                    config=config,
                )
                return extract_audio_from_response(response)

            (raw_audio, mime_type), key_slot = key_pool.execute(_call)
            wav_bytes = ensure_wav_bytes(raw_audio, mime_type=mime_type)
            wav_bytes = normalize_wav_loudness(wav_bytes)
            return wav_bytes, model_name, key_slot
        except QuotaExhaustedError as exc:
            last_quota_exc = exc
            if idx < len(models_to_try) - 1:
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            if (
                (is_quota_error(exc) or is_transient_server_error(exc))
                and idx < len(models_to_try) - 1
            ):
                last_quota_exc = exc
                continue
            raise

    assert last_quota_exc is not None
    raise last_quota_exc


def _pick_edge_tts_voices(language: str, preferred_voice: str = "") -> tuple[str, ...]:
    """Choose ordered Edge TTS neural voices matching the storyboard language."""
    norm = (language or "").strip().lower()
    pref = (preferred_voice or "").strip().lower()
    if _is_amharic_language(norm) or norm in {"ti", "tir", "tigrigna", "tigrinya"}:
        if any(tag in pref for tag in ("ameha", "charon", "puck", "fenrir", "orus", "male")):
            return ("am-ET-AmehaNeural", "am-ET-MekdesNeural")
        return ("am-ET-MekdesNeural", "am-ET-AmehaNeural")
    if norm in {"en", "eng", "english"} or norm.startswith("eng"):
        return ("en-US-JennyNeural", "en-US-AriaNeural")
    return ("am-ET-MekdesNeural", "am-ET-AmehaNeural")


def _mp3_bytes_to_wav_bytes(mp3_bytes: bytes, *, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Transcode MP3 bytes to loudness-normalized 24 kHz mono PCM WAV via FFmpeg."""
    if not mp3_bytes:
        raise RuntimeError("Empty audio payload from edge-tts.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src_mp3 = tmp_dir / "tts.mp3"
        out_wav = tmp_dir / "tts.wav"
        src_mp3.write_bytes(mp3_bytes)
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src_mp3),
                "-ac",
                str(DEFAULT_CHANNELS),
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_wav.is_file():
            raise RuntimeError(f"FFmpeg MP3->WAV conversion failed: {proc.stderr.strip()}")
        return normalize_wav_loudness(out_wav.read_bytes())


def synthesize_edge_tts_wav(
    narration_text: str,
    *,
    language: str = "am",
    preferred_voice: str = "",
) -> tuple[bytes, str]:
    """Synthesize speech using optional `edge-tts` package and return (wav_bytes, voice_id)."""
    edge_tts = importlib.import_module("edge_tts")
    voices = _pick_edge_tts_voices(language, preferred_voice)

    async def _gen_mp3(voice_id: str) -> bytes:
        comm = edge_tts.Communicate(narration_text, voice_id)
        chunks = bytearray()
        async for msg in comm.stream():
            if msg.get("type") == "audio" and msg.get("data"):
                chunks.extend(msg["data"])
        return bytes(chunks)

    def _run_async(voice_id: str) -> bytes:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_gen_mp3(voice_id))
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, _gen_mp3(voice_id)).result()

    last_exc: BaseException | None = None
    for voice_id in voices:
        try:
            mp3_bytes = _run_async(voice_id)
            wav_bytes = _mp3_bytes_to_wav_bytes(mp3_bytes)
            return wav_bytes, voice_id
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue

    assert last_exc is not None
    raise last_exc


def generate_silent_fallback_wav(
    target_shot_duration_s: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> bytes:
    """Create a valid silent WAV sized cleanly to the shot's planned narration duration."""
    target_s = float(target_shot_duration_s)
    dur_s = max(0.5, target_s - 0.35) if target_s > 0.85 else max(0.1, target_s)
    n_frames = max(1, int(round(dur_s * sample_rate)))
    return pcm_to_wav_bytes(b"\x00\x00" * n_frames, sample_rate=sample_rate)


def _synthesize_local_quota_fallback(
    *,
    narration_text: str,
    language: str,
    preferred_voice: str,
    shot_duration_s: float,
    edge_tts_fn: Callable[..., tuple[bytes, str]] | None = None,
) -> tuple[bytes, str, str]:
    """Produce a valid local fallback WAV via edge-tts or silence so assembly never fails."""
    synth_edge = edge_tts_fn or (
        lambda text, lang, pref_v: synthesize_edge_tts_wav(
            text,
            language=lang,
            preferred_voice=pref_v,
        )
    )
    try:
        wav_bytes, edge_voice = synth_edge(narration_text, language, preferred_voice)
        return (
            ensure_wav_bytes(wav_bytes),
            f"edge-tts:{edge_voice}",
            "gemini_tts_quota_exhausted_edge_tts_fallback",
        )
    except Exception:  # noqa: BLE001
        return (
            generate_silent_fallback_wav(shot_duration_s),
            "local-silence-fallback",
            "gemini_tts_quota_exhausted_local_silence_fallback",
        )


def run_narration_stage(
    storyboard_path: Path | str = STORYBOARD_PATH,
    *,
    output_dir: Path | str = NARRATION_DIR,
    key_pool: ApiKeyPool | None = None,
    cache: StageCache | None = None,
    logger: RunLogger | None = None,
    client_factory: Callable[[str], Any] = default_client_factory,
    primary_model: str = PRIMARY_TTS_MODEL,
    fallback_model: str = FALLBACK_TTS_MODEL,
    edge_tts_fn: Callable[..., tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    """Synthesize per-shot narration WAVs, write timings.json, and log all runs."""
    ensure_output_dirs()
    storyboard = validate_storyboard(storyboard_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_cache = cache or StageCache()
    run_logger = logger or RunLogger()
    pool = key_pool  # Lazily initialized only if a cache miss requires an API call.

    project = storyboard["project"]
    language = str(project.get("language") or "").strip()
    language_lock_prefix = build_language_lock_instruction(language)
    voice = str(project["narrator_voice"]).strip()
    if not voice:
        raise ValueError("storyboard.project.narrator_voice must be non-empty.")
    style = project["narrator_style"]
    pacing = project["narrator_pacing"]
    combined_style = build_combined_style(style, pacing, language=language)
    tts_seed = DEFAULT_TTS_SEED
    tts_temperature = DEFAULT_TTS_TEMPERATURE

    shot_results: list[ShotNarrationResult] = []
    timings_entries: list[dict[str, Any]] = []

    for shot in storyboard["shots"]:
        shot_id = shot["id"]
        narration_text = shot["narration_text"]
        wav_path = out_dir / f"{shot_id}.wav"

        cache_inputs = {
            "model": primary_model,
            "language": language,
            "language_lock_prefix": language_lock_prefix,
            "combined_style": combined_style,
            "tts_seed": tts_seed,
            "tts_temperature": tts_temperature,
            "voice": voice,
            "style": style,
            "pacing": pacing,
            "narration_text": narration_text,
        }

        t0 = time.perf_counter()
        hit, input_hash, meta = stage_cache.check(
            stage="narration",
            shot_id=shot_id,
            output_path=wav_path,
            inputs=cache_inputs,
        )

        fallback_reason: str | None = None
        if hit and meta is not None:
            latency_s = time.perf_counter() - t0
            actual_model = str(meta.get("extra", {}).get("actual_model", primary_model))
            cached_fb = meta.get("extra", {}).get("fallback_reason")
            fallback_reason = str(cached_fb) if cached_fb else None
            duration_s, rate, channels, width = measure_wav(wav_path)
            run_logger.log(
                stage="narration",
                shot_id=shot_id,
                model=actual_model,
                params={"voice": voice, "text_chars": len(narration_text)},
                latency_s=latency_s,
                key_slot=None,
                cache_hit=True,
                status="ok",
            )
            result = ShotNarrationResult(
                shot_id=shot_id,
                wav_path=wav_path,
                duration_s=duration_s,
                sample_rate=rate,
                channels=channels,
                sample_width=width,
                model=actual_model,
                key_slot=None,
                cache_hit=True,
                latency_s=latency_s,
            )
        else:
            key_slot: int | None = None
            used_model = primary_model
            fallback_reason: str | None = None
            upstream_quota_error: str | None = None
            try:
                if not narration_text.strip():
                    silence_frames = int(round(float(shot["duration_s"]) * DEFAULT_SAMPLE_RATE))
                    wav_bytes = pcm_to_wav_bytes(b"\x00\x00" * silence_frames)
                    used_model = "silence"
                else:
                    if pool is None:
                        pool = ApiKeyPool()
                    try:
                        wav_bytes, used_model, key_slot = synthesize_tts_audio(
                            narration_text=narration_text,
                            voice=voice,
                            style=style,
                            pacing=pacing,
                            language=language,
                            seed=tts_seed,
                            temperature=tts_temperature,
                            key_pool=pool,
                            client_factory=client_factory,
                            primary_model=primary_model,
                            fallback_model=fallback_model,
                        )
                    except Exception as tts_exc:  # noqa: BLE001
                        if not (
                            isinstance(tts_exc, QuotaExhaustedError)
                            or is_quota_error(tts_exc)
                            or is_transient_server_error(tts_exc)
                        ):
                            raise
                        upstream_quota_error = pool.redact(str(tts_exc))
                        wav_bytes, used_model, fallback_reason = _synthesize_local_quota_fallback(
                            narration_text=narration_text,
                            language=language,
                            preferred_voice=voice,
                            shot_duration_s=float(shot["duration_s"]),
                            edge_tts_fn=edge_tts_fn,
                        )
                        key_slot = None

                wav_path.write_bytes(wav_bytes)
                meta_hash = f"{input_hash}:fallback" if fallback_reason else input_hash
                stage_cache.write_meta(
                    stage="narration",
                    shot_id=shot_id,
                    output_path=wav_path,
                    input_hash=meta_hash,
                    extra={
                        "actual_model": used_model,
                        "voice": voice,
                        **({"fallback": True, "fallback_reason": fallback_reason} if fallback_reason else {}),
                    },
                )
                latency_s = time.perf_counter() - t0
                duration_s, rate, channels, width = measure_wav(wav_path)

                log_params: dict[str, Any] = {"voice": voice, "text_chars": len(narration_text)}
                if fallback_reason:
                    log_params["fallback"] = True
                    log_params["fallback_reason"] = fallback_reason
                    log_params["upstream_error"] = upstream_quota_error

                run_logger.log(
                    stage="narration",
                    shot_id=shot_id,
                    model=used_model,
                    params=log_params,
                    latency_s=latency_s,
                    key_slot=key_slot,
                    cache_hit=False,
                    status="ok",
                )
                result = ShotNarrationResult(
                    shot_id=shot_id,
                    wav_path=wav_path,
                    duration_s=duration_s,
                    sample_rate=rate,
                    channels=channels,
                    sample_width=width,
                    model=used_model,
                    key_slot=key_slot,
                    cache_hit=False,
                    latency_s=latency_s,
                )
            except Exception as exc:  # noqa: BLE001
                latency_s = time.perf_counter() - t0
                err_msg = pool.redact(str(exc)) if pool is not None else str(exc)
                run_logger.log(
                    stage="narration",
                    shot_id=shot_id,
                    model=used_model,
                    params={"voice": voice, "text_chars": len(narration_text)},
                    latency_s=latency_s,
                    key_slot=key_slot,
                    cache_hit=False,
                    status="error",
                    error=err_msg,
                )
                raise

        shot_results.append(result)
        timing_entry: dict[str, Any] = {
            "shot_id": result.shot_id,
            "wav_path": result.wav_path.as_posix(),
            "duration_s": round(result.duration_s, 4),
            "sample_rate": result.sample_rate,
            "channels": result.channels,
            "sample_width": result.sample_width,
            "target_duration_s": float(shot["duration_s"]),
            "narration_text": narration_text,
            "subtitle_en": shot["subtitle_en"],
            "model": result.model,
            "cache_hit": result.cache_hit,
        }
        if fallback_reason:
            timing_entry["fallback_reason"] = fallback_reason
        timings_entries.append(timing_entry)

    manifest = {
        "title": project["title"],
        "language": project["language"],
        "narrator_voice": voice,
        "total_narration_s": round(sum(r.duration_s for r in shot_results), 4),
        "shots": timings_entries,
    }
    timings_path = out_dir / "timings.json"
    timings_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m pipeline.stage_narration [storyboard.json]`."""
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else STORYBOARD_PATH
    manifest = run_narration_stage(target)
    print(
        f"Narration complete: {len(manifest['shots'])} shots, "
        f"{manifest['total_narration_s']:.2f}s speech -> "
        f"{(NARRATION_DIR / 'timings.json').as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
