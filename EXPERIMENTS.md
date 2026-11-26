# Experiments Log (`EXPERIMENTS.md`)

Every experiment follows **Hypothesis → Change → Observed Result → Decision**, backed by evidence in [`runs.jsonl`](runs.jsonl), [`pipeline/`](pipeline/), and [`tests/`](tests/).

---

## Experiment 1 — Gemini 3.8 TTS API Version (`v1` vs `v1beta`)
- **Hypothesis:** Pinning `google-genai` `Client` to `v1beta` will enable `speechConfig` and `Part.speech_metadata` for `gemini-3.8-flash-tts`, whereas default `v1` rejects them.
- **Change:** Updated `default_client_factory` in [`pipeline/stage_narration.py`](pipeline/stage_narration.py) to pass `http_options=types.HttpOptions(api_version="v1beta")`.
- **Result:** Confirmed. `v1` returned `400 INVALID_ARGUMENT` (`Unknown name "speechMetadata"`), whereas `v1beta` succeeded on both `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` (`runs.jsonl`).
- **Decision:** Keep `v1beta` pinned in `default_client_factory`.

## Experiment 2 — Verbatim TTS Text + `SpeechMetadata` Delivery Control
- **Hypothesis:** Passing delivery instructions via `types.SpeechMetadata(style=...)` while keeping `Part.text` strictly verbatim prevents Gemini TTS from speaking stage directions aloud.
- **Change:** Combined `narrator_style` and `narrator_pacing` inside `SpeechMetadata(style=...)` in [`pipeline/stage_narration.py`](pipeline/stage_narration.py) after verifying `SpeechMetadata` forbids an extra `pacing` field.
- **Result:** Confirmed. Spoken audio in `outputs/narration/shot_01.wav`..`shot_08.wav` synthesized only the verbatim lines cleanly across English, Amharic, and Tigrinya runs (`runs.jsonl`).
- **Decision:** Enforce verbatim `Part.text` and verify it in `tests/test_narration.py`.

## Experiment 3 — Gemini Structured Output Schema Sanitization (`app.py`)
- **Hypothesis:** Stripping Draft 2020-12 keywords (`exclusiveMinimum`, `$schema`, `$id`, `uniqueItems`, `additionalProperties`) from the schema passed to Gemini `response_schema` while keeping strict local validation will allow structured storyboard generation without `400 INVALID_ARGUMENT`.
- **Change:** Implemented `_sanitize_schema_for_gemini` and `_build_gemini_storyboard_schema` in [`app.py`](app.py), converting `exclusiveMinimum: 0` → `minimum: 0.1` and preserving full Pydantic + `jsonschema` validation locally.
- **Result:** Confirmed. `runs.jsonl` (`18:46:28` & `18:49:56`) logged the pre-fix validation/400 errors; after the fix (`18:57:18` & `19:11:36`), `gemini-3.6-flash` returned valid 8-shot storyboards passing `Storyboard.model_validate` and `validate_storyboard_data`.
- **Decision:** Keep dual validation: sanitized schema for Gemini, strict Draft 2020-12 schema locally.

## Experiment 4 — `libass` Subtitle Sizing & `MarginV` on `1080x1920` Vertical Video
- **Hypothesis:** Because FFmpeg's `subtitles` filter converts `.srt` files using a `384x288` virtual `PlayResY=288` canvas, `FontSize=20, MarginV=140` scales by `1920/288 = 6.67x` (~133px tall at ~49% screen height), obscuring faces. Lowering `FontSize=7` and `MarginV=26` will place compact subtitles in the lower 87–91% safe band.
- **Change:** Measured single-frame FFmpeg subtitle bounding boxes with Pillow across resolutions, then updated [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) (`16:9`: `FontSize=12, MarginV=18`; `9:16`: `FontSize=7, MarginV=26, Outline=1.2`).
- **Result:** Confirmed via FFmpeg + Pillow pixel measurement:
  - `1920x1080` (`fs=12, mv=18`): `bbox=(427, 975, 1493, 1013)` → `y=90%–94%`, `38px` tall.
  - `1080x1920` (`fs=7, mv=26`): `bbox=(256, 1661, 822, 1747)` → `y=87%–91%`, `86px` wrapped height.
- **Decision:** Ship separate calibrated `FontSize`/`MarginV` presets per aspect ratio.

## Experiment 5 — Windows TLS Verification for Cloudflare `requests` Calls
- **Hypothesis:** Injecting the OS trust store via `truststore.inject_into_ssl()` will fix `requests` `SSLCertVerificationError` against `api.cloudflare.com` on Windows without disabling TLS verification.
- **Change:** Added `truststore.inject_into_ssl()` in [`pipeline/config.py`](pipeline/config.py).
- **Result:** Confirmed. `runs.jsonl` (`16:58:57`) logged `SSLCertVerificationError` before the fix; after adding `truststore`, `smoke_cloudflare` (`17:10:54`) returned `status="ok"` (`0.91s`) and 22 subsequent FLUX.2 image calls succeeded.
- **Decision:** Keep `truststore` in `requirements.txt` and `pipeline/config.py`.

## Experiment 6 — FFmpeg Audio Looping Stability in `stage_radio_cut.py`
- **Hypothesis:** Replacing `aloop=loop=-1:size=2e+09` + `-shortest` with input-level `-stream_loop -1` and explicit `-t` prevents intermittent FFmpeg duration truncation.
- **Change:** Updated `render_radio_cut_video` in [`pipeline/stage_radio_cut.py`](pipeline/stage_radio_cut.py).
- **Result:** Confirmed. Resolved an intermittent `1.79s` vs `2.40s` truncation in `test_radio_cut_renders_mp4_with_placeholder_music_and_subtitles`.
- **Decision:** Standardize `-stream_loop -1` with explicit `-t` across both `stage_radio_cut.py` and `stage_assemble.py`.

## Experiment 7 — Per-Shot SHA-256 Content-Addressed Caching
- **Hypothesis:** Hashing each shot's inputs and dependency file SHA-256 into `.meta.json` sidecars will allow editing a single shot in `storyboard.json` to regenerate only that shot, skipping all unchanged API calls.
- **Change:** Implemented `StageCache` in [`pipeline/cache.py`](pipeline/cache.py) and wired it into `narration`, `keyframes`, `shots`, and `music`.
- **Result:** Confirmed in `runs.jsonl` (`18:33:10`–`18:33:11`): after editing only `shot_01`'s narration, `shot_01` regenerated (`cache_hit=false`, `13.95s` TTS + `1.05s` shot), while `shot_02`, `shot_03`, `character_sheet`, and all 3 keyframes returned `cache_hit=true` in `0.0009s–0.0092s` (`$0.00` spent).
- **Decision:** Keep SHA-256 sidecar caching mandatory for every generative stage.

## Experiment 8 — Multi-Key Rotation & Model Failover Under Free-Tier Quotas
- **Hypothesis:** Combining comma-separated `GEMINI_API_KEYS` rotation (`ApiKeyPool`) with automatic model failover (`gemini-3.8-flash` → `3.6-flash` and `gemini-3.8-flash-tts` → `3.8-flash-lite-tts`) will let an 8-shot pipeline finish despite `429` and `503` spikes.
- **Change:** Built [`pipeline/key_pool.py`](pipeline/key_pool.py) with exponential backoff and wired model fallback into `stage_narration.py`, `smoke_test.py`, and `app.py`.
- **Result:** Confirmed in `runs.jsonl` (`18:58:21`–`19:02:48`): across an 8-shot Amharic run, the pool alternated `key_slot: 0` and `key_slot: 1` and failed over between `gemini-3.8-flash-tts` (2 shots) and `gemini-3.8-flash-lite-tts` (6 shots) to complete all 8 shots without aborting.
- **Decision:** Keep `ApiKeyPool` + model failover as the default Gemini transport layer.

## Experiment 9 — Character Reference Conditioning + Centered `1024x1024` Framing
- **Hypothesis:** Generating a dedicated `character_sheet.png` first and passing it via FLUX.2 `multipart/form-data` (`input_image_0`) with centered `1024x1024` composition will keep character identity consistent and prevent faces from being cropped off in both `16:9` and `9:16` exports.
- **Change:** Added Step A (`character_sheet.png`) → Step B (`input_image_0` when `use_reference=true`) and centered safe-margin prompt suffix in [`pipeline/stage_keyframes.py`](pipeline/stage_keyframes.py).
- **Result:** Confirmed across 8-shot runs in `runs.jsonl` (`19:03:09`–`19:05:13` and `20:36:19`–`20:37:49`): `character_sheet.png` generated in ~20s, conditioned all character shots (`use_reference=true`), and cropped cleanly to both `1920x1080` and `1080x1920` in `stage_assemble.py`.
- **Decision:** Keep `1024x1024` centered reference-conditioned keyframes as the standard visual contract.

## Experiment 10 — Proportional Storyboard Duration Normalization (`60–90s` Target)
- **Hypothesis:** LLM-generated storyboards frequently undershoot (e.g., `40s`) or overshoot (`120s`) the `60–90s` short-film requirement; proportionally rescaling `shot.duration_s` into `64–78s` (clamped `5–10s/shot`) before assembly will guarantee compliant runtimes.
- **Change:** Added `_normalize_storyboard_durations` in [`app.py`](app.py) and unit tests in [`tests/test_app_ui.py`](tests/test_app_ui.py).
- **Result:** Confirmed. Both 8-shot full runs in `runs.jsonl` (`19:07:13` and `20:40:00`) assembled to **`65.14s`** total (including the `3.0s` end card), and unit tests verify `40s` and `120s` inputs normalize into `64–78s`.
- **Decision:** Keep automatic duration normalization in the storyboard generation path.