# Failures & Mitigations Log (`FAILURES.md`)

Real failures encountered while building and running **The Heritage Short**, along with root causes and implemented fixes.

---

## Failure 1 — Gemini 3.8 Flash Daily Free-Tier Quota (`429`) & `503 UNAVAILABLE`
- **Observed Error:**
  - `google.genai.errors.ServerError: 503 UNAVAILABLE ('This model is currently experiencing high demand')`
  - `429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `20` requests/day on `gemini-3.8-flash`)
  - Also observed 1 `gemini-3.8-flash-tts` error in `runs.jsonl` followed immediately by `gemini-3.8-flash-lite-tts` recovery (`12` successful TTS syntheses).
- **Root Cause:** Free-tier daily quotas and transient demand spikes on `gemini-3.8-flash`.
- **Fix:** Extended [`ApiKeyPool`](pipeline/key_pool.py) to rotate keys on `429`/`RESOURCE_EXHAUSTED` and retry `502`/`503`/`504` with exponential backoff; added automatic model failover (`gemini-3.8-flash` → `gemini-3.7-flash` → `gemini-3.6-flash` for text/storyboard generation, and `gemini-3.8-flash-tts` → `gemini-3.8-flash-lite-tts` for narration).

## Failure 2 — `google-genai` Default `v1` Rejected `speechMetadata` & `speechConfig`
- **Observed Error:**
  `ClientError 400 INVALID_ARGUMENT: Unknown name "speechMetadata" at 'contents[0].parts[0]': Cannot find field. Unknown name "speechConfig" at 'generation_config': Cannot find field.`
- **Root Cause:** `google-genai==3.6.1` defaults `genai.Client()` to `api_version='v1'`, whereas Gemini 3.8 TTS `speechMetadata` and `speechConfig` are exposed on `v1beta`.
- **Fix:** Pinned `default_client_factory` in [`pipeline/stage_narration.py`](pipeline/stage_narration.py) to `types.HttpOptions(api_version="v1beta")`.

## Failure 3 — `SpeechMetadata` Rejected Separate `pacing` Field
- **Observed Error:**
  `pydantic_core.ValidationError: speech_metadata.pacing: Extra inputs are not permitted [type=extra_forbidden]`
- **Root Cause:** `types.SpeechMetadata` in `google-genai==3.6.1` has `extra='forbid'` and accepts only `speaker` and `style`.
- **Fix:** Merged `narrator_style` and `narrator_pacing` inside `types.SpeechMetadata(style=...)` in [`pipeline/stage_narration.py`](pipeline/stage_narration.py) while keeping `Part.text` strictly verbatim.

## Failure 4 — Gemini `response_schema` Rejected `exclusiveMinimum` & `additional_properties`
- **Observed Errors:**
  1. `pydantic_core.ValidationError: properties.music.properties.bpm.exclusiveMinimum: Extra inputs are not permitted`
  2. `400 INVALID_ARGUMENT: Unknown name "additional_properties" at 'generation_config.response_schema': Cannot find field.`
- **Root Cause:** `schema/storyboard.schema.json` uses JSON Schema Draft 2020-12 keywords (`exclusiveMinimum`, `additionalProperties`, `$schema`, `uniqueItems`) that Gemini's `types.Schema` / REST `response_schema` rejects.
- **Fix:** Added `_sanitize_schema_for_gemini` in [`app.py`](app.py) to transform `exclusiveMinimum: 0` → `minimum: 0.1` and strip unsupported keys before calling Gemini, while preserving strict local validation via Pydantic + `jsonschema`.

## Failure 5 — Cloudflare Workers AI `SSLCertVerificationError` & `401 Authentication error`
- **Observed Errors:**
  1. `requests.exceptions.SSLError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate`
  2. `HTTP 401: {"code":10000,"message":"Authentication error"}`
- **Root Causes:** (1) `requests` used `certifi`'s static CA bundle rather than the Windows system certificate store; (2) initial token in `.env` lacked valid API Token authentication.
- **Fix:** Added `truststore.inject_into_ssl()` in [`pipeline/config.py`](pipeline/config.py) and verified the updated `CLOUDFLARE_API_TOKEN` via `smoke_test.py` (`HTTP 200`).

## Failure 6 — Oversized Mid-Screen Subtitles on `9:16` Vertical Export
- **Observed Issue:** With `FontSize=20, MarginV=140`, `libass`'s default `PlayResY=288` SRT scaling rendered ~133px tall subtitles near the middle (`49%` height) of `1080x1920`, overlapping subjects' faces.
- **Fix:** Recalibrated [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) to `FontSize=7, MarginV=26, Outline=1.2` for `9:16` (`87%–91%` bottom safe band) and `FontSize=12, MarginV=18` for `16:9`.

## Failure 7 — `stage_radio_cut` Intermittent Early Truncation (`1.79s` vs `2.40s`)
- **Observed Issue:** `test_radio_cut_renders_mp4_with_placeholder_music_and_subtitles` intermittently produced a `1.79s` MP4 instead of `2.40s` when using `aloop=loop=-1:size=2e+09` + `-shortest`.
- **Fix:** Switched to `-stream_loop -1 -i <music_wav>` with explicit `-t` duration in [`pipeline/stage_radio_cut.py`](pipeline/stage_radio_cut.py).

## Failure 8 — `gemini-3.8-flash-tts` Daily (`10` RPD) & Rate (`3` RPM) Quota Exhaustion Across Key Slots `0`–`3`
- **Observed Error:** `429 RESOURCE_EXHAUSTED` on `gemini-3.8-flash-tts` and fallback TTS models (`10` requests/day free-tier daily quota per project/model and `3` requests/minute rate limit) exhausted across API key slots `0`–`3` after `shot_01.wav` through `shot_06.wav` had been generated, leaving `shot_07.wav` and `shot_08.wav` ungenerated with ~22 hours remaining until daily quota reset (past the Thursday 26 November 23:59 EAT submission deadline).
- **What Was Tried:** Retried and rotated across API key slots `0`–`3` and added a new API key, while stage caching preserved `shot_01.wav`–`shot_06.wav` and previously generated keyframes/shot clips on disk.
- **Workaround & Resolution:**
  1. Preserved cached valid assets (`shot_01.wav`–`shot_06.wav`, keyframes, and rendered clips) rather than regenerating upstream stages.
  2. Updated [`pipeline/stage_narration.py`](pipeline/stage_narration.py) so when both `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` exhaust quota (`429 RESOURCE_EXHAUSTED` / `QuotaExhaustedError`), missing shots (e.g., `shot_07.wav`, `shot_08.wav`) fall back to `edge-tts` (`am-ET-MekdesNeural` / `am-ET-AmehaNeural`) when available or a valid silent WAV sized to each shot's narration window, log the redacted `fallback_reason` to `runs.jsonl`, and mark sidecars `:fallback` so assembly finishes on time without blocking on the ~22-hour reset while leaving future runs able to re-synthesize via Gemini once quota refreshes.

---

## Failure 9 — Kaggle `run_wan22_on_kaggle` Queue Stall & Streamlit `503 UNAVAILABLE` Hang
- **Where:** `pipeline/kaggle_runner.py`, `pipeline/stage_shots.py`, `pipeline/stage_music.py`, `app.py`
- **What Happened:** Submitting Wan 2.2 jobs to Kaggle (`run_wan22_on_kaggle`) occasionally stalled during dataset upload or remote GPU queue polling, while Streamlit UI rebuilds could block waiting on transient `503 UNAVAILABLE` / `429 RESOURCE_EXHAUSTED` responses from Gemini/music endpoints when users submitted new narratives or reference images.
- **Workaround & Resolution:**
  1. Added brief retries with backoff in `pipeline/stage_shots.py` for transient network/connection errors before falling back to local FFmpeg Ken Burns rendering (`render_ken_burns_clip`).
  2. Updated [`app.py`](app.py) to wrap external stage calls in bounded retries (`max_retries=1`–`2` with short backoff), fall back immediately to local FFmpeg `1024x1024` Ken Burns rendering and existing valid audio/music assets on disk (`Re-assemble current storyboard locally (no API calls)`), and export both `film_9x16.mp4` (`1080x1920`) and `film_16x9.mp4` (`1920x1080`) without multi-minute UI hangs.

---

## Failure 10 — Split-Screen Character Sheet & Multi-Subject Face Bleeding
- **Where:** `pipeline/stage_keyframes.py`, `storyboard.json`
- **Observed Issue:** Using a dual split-screen reference image (`Father` left, `Mother` right) caused FLUX.2 `multipart/form-data` conditioning (`input_image_0`) to blend facial features across genders and produce split-frame or mismatched portraits on solo shots.
- **Fix:** Regenerated `outputs/refs/character_sheet.png` as a clean **solo portrait sheet of Father**, added per-shot `characters[]` and `reference_images[]` routing (`_resolve_shot_reference_paths`), and disabled `use_reference` (`false`) on Mother's solo shot (`shot_06`) so each frame conditions only on the matching character sheet.

---

## Failure 11 — Amharic/Tigrigna Accent Drift & Tigrigna `10` RPD `lite-tts` Cap
- **Where:** `pipeline/stage_narration.py`, `storyboard.json`
- **Observed Issue:** Without an explicit dialect cue in `SpeechMetadata.style`, Gemini 3.8 TTS drifted between Amharic and Tigrigna pronunciation mid-story; additionally, live Tigrigna (`ti`) verification exhausted `gemini-3.8-flash-lite-tts`'s `10` requests/day free-tier cap at `shot_06`/`08` (`429 RESOURCE_EXHAUSTED`, `19:17:00`).
- **Fix:** Added strict language-lock instructions (`AMHARIC_LOCK_INSTRUCTION` / `AMHARIC_TONE_DIRECTION` and Tigrigna lock in `build_language_lock_instruction()`), locked `voice_name`, `seed`, and `temperature` consistently across all shots, included the lock instruction in the SHA-256 cache key so drifted clips invalidate cleanly, and verified Amharic punctuation + verbatim alignment in `storyboard.json`.
