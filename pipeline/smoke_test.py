"""Smoke test checking Gemini 3.8 Flash text, Gemini 3.8 Flash TTS, and FFmpeg."""

from __future__ import annotations

from pathlib import Path
import subprocess
import time
from typing import Any, Callable

import requests

from pipeline.config import NARRATION_DIR, ensure_output_dirs, get_cloudflare_credentials
from pipeline.key_pool import ApiKeyPool, is_quota_error, is_transient_server_error
from pipeline.logger import RunLogger
from pipeline.stage_narration import (
    FALLBACK_TTS_MODEL,
    PRIMARY_TTS_MODEL,
    default_client_factory,
    measure_wav,
    synthesize_tts_audio,
)

SMOKE_TEXT_MODEL = "gemini-3.8-flash"
SMOKE_TEXT_FALLBACK_MODELS = ("gemini-3.7-flash", "gemini-3.6-flash")
SMOKE_TTS_PHRASE = "Highland morning awakens."


def _redact_cf_token(text: str, token: str) -> str:
    if token and len(token) >= 4:
        return text.replace(token, "[REDACTED_TOKEN]")
    return text


def run_smoke_test(
    *,
    key_pool: ApiKeyPool | None = None,
    logger: RunLogger | None = None,
    client_factory: Callable[[str], Any] = default_client_factory,
    output_dir: Path | str = NARRATION_DIR,
    subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    cf_credentials_fn: Callable[[], tuple[str, str]] = get_cloudflare_credentials,
    cf_get_fn: Callable[..., requests.Response] = requests.get,
) -> dict[str, Any]:
    """Run minimal Gemini text, Gemini 3-word TTS, FFmpeg, and Cloudflare Workers AI checks."""
    ensure_output_dirs()
    pool = key_pool or ApiKeyPool()
    run_logger = logger or RunLogger()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tiny Gemini 3.8 Flash text check (with fallback if 503/quota occurs)
    t0 = time.perf_counter()
    used_text_model = SMOKE_TEXT_MODEL
    text_models = (SMOKE_TEXT_MODEL, *SMOKE_TEXT_FALLBACK_MODELS)
    try:
        text_reply = ""
        text_slot: int | None = None
        last_exc: BaseException | None = None
        for idx, candidate_model in enumerate(text_models):
            used_text_model = candidate_model
            try:
                def _text_call(api_key: str, m: str = candidate_model) -> str:
                    client = client_factory(api_key)
                    resp = client.models.generate_content(
                        model=m,
                        contents="Reply with OK.",
                    )
                    return str(getattr(resp, "text", "") or "").strip()

                text_reply, text_slot = pool.execute(_text_call)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if (is_quota_error(exc) or is_transient_server_error(exc)) and idx < len(text_models) - 1:
                    continue
                raise
        else:
            assert last_exc is not None
            raise last_exc

        text_latency = time.perf_counter() - t0
        run_logger.log(
            stage="smoke_text",
            shot_id="smoke",
            model=used_text_model,
            params={"prompt": "Reply with OK."},
            latency_s=text_latency,
            key_slot=text_slot,
            cache_hit=False,
            status="ok",
        )
    except Exception as exc:  # noqa: BLE001
        run_logger.log(
            stage="smoke_text",
            shot_id="smoke",
            model=used_text_model,
            params={"prompt": "Reply with OK."},
            latency_s=time.perf_counter() - t0,
            key_slot=None,
            cache_hit=False,
            status="error",
            error=pool.redact(str(exc)),
        )
        raise

    # 2. Tiny 3-word Gemini 3.8 Flash TTS check
    t1 = time.perf_counter()
    smoke_wav = out_dir / "_smoke_test.wav"
    try:
        wav_bytes, tts_model, tts_slot = synthesize_tts_audio(
            narration_text=SMOKE_TTS_PHRASE,
            voice="Charon",
            style="Warm storyteller.",
            pacing="Measured.",
            key_pool=pool,
            client_factory=client_factory,
            primary_model=PRIMARY_TTS_MODEL,
            fallback_model=FALLBACK_TTS_MODEL,
        )
        smoke_wav.write_bytes(wav_bytes)
        tts_duration_s, sample_rate, _, _ = measure_wav(smoke_wav)
        tts_latency = time.perf_counter() - t1
        run_logger.log(
            stage="smoke_tts",
            shot_id="smoke",
            model=tts_model,
            params={"voice": "Charon", "words": 3, "sample_rate": sample_rate},
            latency_s=tts_latency,
            key_slot=tts_slot,
            cache_hit=False,
            status="ok",
        )
    except Exception as exc:  # noqa: BLE001
        run_logger.log(
            stage="smoke_tts",
            shot_id="smoke",
            model=PRIMARY_TTS_MODEL,
            params={"voice": "Charon", "words": 3},
            latency_s=time.perf_counter() - t1,
            key_slot=None,
            cache_hit=False,
            status="error",
            error=pool.redact(str(exc)),
        )
        raise

    # 3. FFmpeg -version check
    t2 = time.perf_counter()
    proc = subprocess_runner(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True,
        check=False,
    )
    ffmpeg_latency = time.perf_counter() - t2
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        run_logger.log(
            stage="smoke_ffmpeg",
            shot_id="smoke",
            model="ffmpeg",
            params={"args": ["-version"]},
            latency_s=ffmpeg_latency,
            cache_hit=False,
            status="error",
            error=err,
        )
        raise RuntimeError(f"ffmpeg -version failed: {err}")

    ffmpeg_line = (proc.stdout or "").splitlines()[0] if proc.stdout else "ffmpeg ok"
    run_logger.log(
        stage="smoke_ffmpeg",
        shot_id="smoke",
        model="ffmpeg",
        params={"version": ffmpeg_line},
        latency_s=ffmpeg_latency,
        cache_hit=False,
        status="ok",
    )

    # 4. Cloudflare Workers AI endpoint auth & model search check
    t3 = time.perf_counter()
    cf_token = ""
    cf_url = ""
    try:
        account_id, cf_token = cf_credentials_fn()
        cf_url = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
            "/ai/models/search?search=flux-2-klein&per_page=1"
        )
        cf_resp = cf_get_fn(
            cf_url,
            headers={"Authorization": f"Bearer {cf_token}"},
            timeout=30,
        )
        cf_latency = time.perf_counter() - t3
        if cf_resp.status_code >= 400:
            raise RuntimeError(
                _redact_cf_token(
                    f"HTTP {cf_resp.status_code} from Cloudflare Workers AI: {cf_resp.text[:300]}",
                    cf_token,
                )
            )
        cf_payload = cf_resp.json()
        if isinstance(cf_payload, dict) and cf_payload.get("success") is False:
            raise RuntimeError(
                _redact_cf_token(
                    f"Cloudflare Workers AI auth check failed: {cf_payload.get('errors')}",
                    cf_token,
                )
            )
        cf_models = [
            m.get("name")
            for m in (cf_payload.get("result") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        run_logger.log(
            stage="smoke_cloudflare",
            shot_id="smoke",
            model="workers-ai-auth",
            params={"endpoint": "ai/models/search", "matched_models": cf_models},
            latency_s=cf_latency,
            cache_hit=False,
            status="ok",
        )
    except Exception as exc:  # noqa: BLE001
        run_logger.log(
            stage="smoke_cloudflare",
            shot_id="smoke",
            model="workers-ai-auth",
            params={"endpoint": "ai/models/search"},
            latency_s=time.perf_counter() - t3,
            cache_hit=False,
            status="error",
            error=_redact_cf_token(str(exc), cf_token),
        )
        raise

    return {
        "text_reply": text_reply,
        "text_key_slot": text_slot,
        "tts_wav": smoke_wav,
        "tts_duration_s": tts_duration_s,
        "tts_model": tts_model,
        "tts_key_slot": tts_slot,
        "ffmpeg_version": ffmpeg_line,
        "cloudflare_models": cf_models,
    }


def main() -> int:
    """CLI entrypoint for `python -m pipeline.smoke_test`."""
    summary = run_smoke_test()
    print(
        f"Smoke test passed: text='{summary['text_reply']}' (slot={summary['text_key_slot']}), "
        f"tts={summary['tts_duration_s']:.2f}s ({summary['tts_model']}, slot={summary['tts_key_slot']}), "
        f"ffmpeg='{summary['ffmpeg_version']}', "
        f"cloudflare={summary['cloudflare_models']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
