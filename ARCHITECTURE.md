# System Architecture (`ARCHITECTURE.md`)

**The Heritage Short** is a contract-driven, SHA-256 content-cached, dual-aspect AI short-film pipeline orchestrated around [`storyboard.json`](storyboard.json) and validated against [`schema/storyboard.schema.json`](schema/storyboard.schema.json). Both the headless CLI ([`pipeline/run_all.py`](pipeline/run_all.py)) and the Streamlit studio ([`app.py`](app.py)) read and write the same artifact directories under `outputs/` and record structured telemetry to `runs.jsonl`.

---

## 1. Pipeline Topology

```mermaid
flowchart LR
    SB["storyboard.json\n(Validated Contract)"] --> S1["1. stage_narration.py\nGemini 3.8 TTS\n+ edge-tts / silence fallback"]
    SB --> S2["2. stage_keyframes.py\nCloudflare FLUX.2 / FLUX.1\nRef Sheet -> Matched Shots"]
    S1 --> RC["stage_radio_cut.py\nAudio + SRT Preview"]
    S1 --> S3["3. stage_shots.py\nKaggle Wan 2.2 or\nFFmpeg Ken Burns"]
    S2 --> S3
    KW["outputs/shots_wan/*.mp4\n(Optional Kaggle GPU)"] -.-> S3
    S1 --> S4["4. stage_music.py\nACE-Step score_selected.wav\nor FFmpeg Ambient Pad"]
    KA["outputs/music/score_cand_*.wav\n(Optional Kaggle GPU)"] -.-> S4
    S1 --> S5["5. stage_assemble.py\nPer-clip loudnorm + sidechaincompress\nSubtitles + 3s End Card"]
    S3 --> S5
    S4 --> S5
    S5 --> F16["outputs/final/film_16x9.mp4\n(1920x1080)"]
    S5 --> F9["outputs/final/film_9x16.mp4\n(1080x1920)"]
```

### Stage-by-Stage Inputs, Outputs, and Backends

| Stage | Module | Primary Inputs | Primary Outputs | Backends / Fallbacks |
| --- | --- | --- | --- | --- |
| **Validate** | [`pipeline/validate.py`](pipeline/validate.py) | `storyboard.json`, `schema/storyboard.schema.json` | Validated dict / exit code | `jsonschema.Draft202012Validator` + duplicate `shot.id` check |
| **1. Narration** | [`pipeline/stage_narration.py`](pipeline/stage_narration.py) | `storyboard.json` (`project` + `shots[].narration_text`) | `outputs/narration/{shot_id}.wav`, `*.wav.meta.json`, `outputs/narration/timings.json` | `gemini-3.8-flash-tts` (`v1beta`) → `gemini-3.8-flash-lite-tts` → `edge-tts` (`am-ET-MekdesNeural` / `am-ET-AmehaNeural`) or duration-matched silent WAV |
| **Radio Cut** *(optional)* | [`pipeline/stage_radio_cut.py`](pipeline/stage_radio_cut.py) | `storyboard.json`, `outputs/narration/*.wav`, `outputs/music/*` | `outputs/narration/radio_narration.wav`, `outputs/final/radio_cut.srt`, `outputs/final/radio_cut.mp4` | FFmpeg black-video + `sidechaincompress` + `placeholder_drone.wav` if no score selected |
| **2. Keyframes** | [`pipeline/stage_keyframes.py`](pipeline/stage_keyframes.py) | `storyboard.json`, `outputs/refs/*` | `outputs/refs/character_sheet.png` (and `ref_<key>.png`), `outputs/keyframes/{shot_id}.png` + sidecars | Cloudflare Workers AI `@cf/black-forest-labs/flux-2-klein-4b` / `flux-2-klein-9b` (`multipart/form-data` with `input_image_0`..`3`) or `flux-1-schnell` (JSON) |
| **3. Moving Shots** | [`pipeline/stage_shots.py`](pipeline/stage_shots.py) | `storyboard.json`, `outputs/narration/timings.json`, `outputs/keyframes/{shot_id}.png`, `outputs/shots_wan/{shot_id}.mp4` | `outputs/shots/{shot_id}.mp4`, `*.mp4.meta.json` | `kaggle_runner.run_wan22_on_kaggle()` (`motion_mode="auto"`, retries transient network errors) → FFmpeg 24 fps `zoompan` Ken Burns (`zoom_in`, `zoom_out`, `pan_left`, `pan_right`) |
| **4. Music** | [`pipeline/stage_music.py`](pipeline/stage_music.py) | `storyboard.json`, `outputs/narration/timings.json`, `outputs/music/*` | `outputs/music/score_selected.wav` (or `outputs/music/fallback_score.wav`), `outputs/music/selection.json` | Selected ACE-Step WAV (`find_selected_score` ignores `score_cand_*` and placeholders) → FFmpeg D-major pentatonic ambient pad (`target + 4.0s`) |
| **5. Assemble** | [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) | `storyboard.json`, `outputs/narration/*.wav`, `outputs/shots/*.mp4`, `outputs/music/*` | `outputs/final/subtitles.srt`, `outputs/final/master_audio.wav`, `outputs/final/film_16x9.mp4`, `outputs/final/film_9x16.mp4` | FFmpeg per-shot + bus `loudnorm=I=-16:TP=-1.5:LRA=7`, `sidechaincompress`, final master `loudnorm=I=-14:TP=-1.5:LRA=11`, Pillow `render_end_card_png` (`3.0s`) + dynamic `build_disclosure_line()` |

### How `app.py` Interacts With the Pipeline Contracts

[`app.py`](app.py) operates directly on `storyboard.json` and `outputs/` without altering `pipeline/`'s contract:
- **Storyboard Creation & Backup:** `_generate_family_storyboard()` backs up `storyboard.json` to `storyboard.bak.<timestamp>.json` via `backup_storyboard()`, attempts Gemini structured output (`gemini-3.8-flash` / `gemini-3.7-flash`) using a Draft-2020-12 sanitized schema (`_build_gemini_storyboard_schema()`) and bounded retries (`max_retries=1`), and falls back immediately to `split_narrative_into_shots()` if Gemini returns `503`/`429`/`401` or keys are missing. Every storyboard passes `_reconcile_storyboard_characters()`, `_normalize_storyboard_durations()` (`64–78s` shot sum), Pydantic `Storyboard.model_validate()`, and `validate_storyboard_data()`.
- **Visual Reference Conditioning Without Overwriting Keyframes:** Uploaded images (`png`, `jpg`, `jpeg`, `webp`) are saved to `outputs/references/user_ref_<N>.png`. During rendering, `render_local_film_fast()` invokes `align_keyframe_to_reference()` (Pillow channel mean/stddev transfer + `Image.blend` controlled by the UI slider) to write conditioned copies to `outputs/references/aligned/{shot_id}.png` while keeping `outputs/keyframes/*.png` byte-for-byte untouched.
- **Asset Preservation & Local FFmpeg Render Path:** `clear_stale_video_renders()` removes only stale `outputs/shots/*.mp4` (and `*.mp4.meta.json`) and `outputs/final/*.mp4` before rebuilding, preserving `outputs/narration/*.wav`, `outputs/keyframes/*.png`, and `outputs/music/*`. External fallback calls (missing narration WAVs or music) are wrapped in `run_with_bounded_retry()` (`max_retries=1`), and shot motion renders locally via `_render_ken_burns_clip_at_size()` at neutral `1024x1024` (`24 fps`) before `export_aspect_film()` center-crops and exports BOTH `1080x1920` (`film_9x16.mp4`) and `1920x1080` (`film_16x9.mp4`).

---

## 2. JSON Contracts

### A. `storyboard.json` ([`schema/storyboard.schema.json`](schema/storyboard.schema.json))

Strict JSON Schema Draft 2020-12 (`additionalProperties: false` on root, `project`, `music`, `shots[]`, and `character_profiles[]`):

- **`project`** *(required fields: `title`, `language`, `target_aspect_ratios`, `style_block`, `character_sheet_prompt`, `narrator_voice`, `narrator_style`, `narrator_pacing`, `end_card_text`)*:
  - `language`: `"am"`, `"ti"`, or `"en"`
  - `target_aspect_ratios`: array matching `^[0-9]+:[0-9]+$`, unique items (e.g., `["16:9", "9:16"]`)
  - Optional character-lock fields: `character_bible` (unified string) and `character_profiles[]` (each with required `key`, `label`, `description`, and optional `reference_image`)
- **`music`** *(all required)*:
  - `caption`, `bpm` (`> 0`), `key`, `duration_s` (`> 0`), `instrumental` (boolean), `candidates_seeds` (array of non-negative integers, `minItems: 1`)
- **`shots[]`** *(`3 <= len <= 15` in schema; `8 <= len <= 10` enforced by `app.py`; unique `id` matching `^[a-zA-Z0-9_-]+$`)*:
  - Required per shot: `id`, `reason`, `duration_s` (`> 0`), `shot_type`, `image_prompt`, `motion_prompt`, `seed` (`>= 0`), `narration_text`, `subtitle_en`, `image_model`, `use_reference`
  - Optional per shot: `characters[]` (character keys appearing in the frame), `reference_images[]` (matched ref filenames so solo shots never blend multiple faces)

### B. `outputs/narration/timings.json`

Written by [`pipeline/stage_narration.py`](pipeline/stage_narration.py) from actual `wave` measurements of each generated WAV:

```json
{
  "title": "How My Parents Met",
  "language": "am",
  "narrator_voice": "Aoede",
  "total_narration_s": 58.7,
  "shots": [
    {
      "shot_id": "shot_01",
      "wav_path": "outputs/narration/shot_01.wav",
      "duration_s": 8.33,
      "sample_rate": 24000,
      "channels": 1,
      "sample_width": 2,
      "target_duration_s": 8.0,
      "narration_text": "...",
      "subtitle_en": "...",
      "model": "gemini-3.8-flash-tts",
      "cache_hit": true
    }
  ]
}
```
*(Fallback clips created during Gemini TTS quota exhaustion also record `"fallback_reason"` on their shot entry in `timings.json`.)*

### C. Sidecar Metadata (`*.meta.json` / `*.png.meta`)

[`pipeline/cache.py`](pipeline/cache.py) writes sidecars to `StageCache.meta_path_for(output_path)` (`<output_path>.meta.json`, e.g., `outputs/narration/shot_01.wav.meta.json`, `outputs/shots/shot_01.mp4.meta.json`, `outputs/music/fallback_score.wav.meta.json`), sharing the exact schema used by `outputs/keyframes/shot_01.png.meta`:

- **Narration sidecar (`outputs/narration/shot_01.wav.meta.json`):**
  `created_at`, `extra` (`actual_model`, `voice`, plus `fallback` / `fallback_reason` if fallback), `input_hash`, `output_path`, `shot_id`, `stage`.
- **Keyframe sidecar (`outputs/keyframes/shot_01.png.meta` / `*.png.meta.json`):**
  `created_at`, `extra` (`model`, `reference_image_sha256`, `seed`, `prompt`), `input_hash`, `output_path`, `shot_id`, `stage`.
- **Shot video sidecar (`outputs/shots/shot_01.mp4.meta.json`):**
  `created_at`, `extra` (`motion_mode`, `motion_source`, `source_path`, `target_duration_s`), `input_hash`, `output_path`, `shot_id`, `stage`.

### D. `runs.jsonl` ([`pipeline/logger.py`](pipeline/logger.py))

Append-only UTF-8 JSONL telemetry (protected by a per-path `threading.Lock` and scrubbed against active env secrets):

```json
{"timestamp": "2026-11-26T11:00:46.358013+00:00", "stage": "music", "shot_id": "score", "model": "ffmpeg-ambient-pad", "params": {"mode": "fallback_temp_track", "duration_s": 65.5}, "seed": null, "latency_s": 0.0028, "gpu_minutes": 0.0, "est_cost_usd": 0.0, "key_slot": null, "cache_hit": true, "status": "ok", "error": null}
```

Fields present on every record: `timestamp`, `stage`, `shot_id`, `model`, `params`, `seed`, `latency_s`, `gpu_minutes`, `est_cost_usd`, `key_slot`, `cache_hit`, `status`, `error`. [`pipeline/merge_logs.py`](pipeline/merge_logs.py) deduplicates Kaggle GPU logs (`shots_wan/kaggle_runs.jsonl`, `music/kaggle_music_runs.jsonl`) into `runs.jsonl` using a fingerprint over `(timestamp, stage, shot_id, model, seed, latency_s, gpu_minutes, status)`.

---

## 3. Caching Architecture

[`pipeline/cache.py`](pipeline/cache.py) computes canonical SHA-256 digests (`StageCache.compute_hash`) over `(stage, shot_id, inputs, file_deps)` where each dependency file in `file_deps` contributes `{ "path": ..., "sha256": <file_bytes_sha256> }`:

- **Cache Hit Rule (`StageCache.check`):** Returns `(True, input_hash, meta)` only if **all** of the following hold:
  1. Target media artifact exists (`output_path.is_file()`).
  2. Its sidecar `.meta.json` exists and parses cleanly.
  3. Sidecar `stage`, `shot_id`, and `input_hash` match the newly computed values.
- **Stage Cache Keys:**
  - `narration`: `model`, `language`, `language_lock_prefix`, `combined_style`, `tts_seed`, `tts_temperature`, `voice`, `style`, `pacing`, `narration_text` (fallback clips store `input_hash + ":fallback"` so future runs can retry real Gemini TTS once quota refreshes).
  - `keyframes`: `model`, `prompt`, `seed`, `reference_image_sha256` (single hash or ordered list for multi-ref), plus `file_deps=ref_paths`. Changing a single shot's `image_prompt` or `seed` invalidates **only** that shot; replacing `character_sheet.png` invalidates only shots attached to it.
  - `shots`: `input_media_sha256`, `target_duration_s`, `motion_mode`, plus `file_deps=[source_path]`. Dropping a `shot_XX.mp4` into `outputs/shots_wan/` selectively switches `source_path` and invalidates only that shot.
  - `music`: `selected_acestep` hashes `(mode, score_path, score_sha256)` + `file_deps=[selected]`; `fallback_temp_track` hashes `(mode, target_duration_s, bpm, key)`.
- **Stale-Render Protection (`app.py`):** Before writing a new narrative to `storyboard.json`, `backup_storyboard()` archives the previous contract (`storyboard.bak.<timestamp>.json`) and `clear_stale_video_renders()` unlinks `outputs/shots/*.mp4` (+ `*.mp4.meta.json`) and `outputs/final/*.mp4` so old video clips can never masquerade as a new render, while preserving cached `outputs/narration/*.wav`, `outputs/keyframes/*.png`, and `outputs/music/*`.

---

## 4. Failure Handling & Resilience

| Failure Mode | Code Location | Behavior & Recovery |
| --- | --- | --- |
| **Gemini `429 RESOURCE_EXHAUSTED` / Quota** | [`pipeline/key_pool.py`](pipeline/key_pool.py), [`pipeline/stage_narration.py`](pipeline/stage_narration.py) | `ApiKeyPool` rotates `GEMINI_API_KEYS` slots and retries with exponential backoff (`base_delay=1.0s`, `max_delay=32.0s`) before raising `QuotaExhaustedError`. Already-cached WAVs (`shot_01`..`shot_06`, etc.) remain untouched on disk (`cache_hit=True`). For missing shots, `stage_narration.py` cascades `gemini-3.8-flash-tts` → `gemini-3.8-flash-lite-tts` → `_synthesize_local_quota_fallback()` (`edge-tts` `am-ET-MekdesNeural` / `am-ET-AmehaNeural` if installed, else duration-matched silent WAV `generate_silent_fallback_wav`), tagging `.meta.json` with `:fallback` and logging `fallback_reason` to `runs.jsonl`. |
| **Gemini `503 UNAVAILABLE` / Transient Server Error** | [`pipeline/key_pool.py`](pipeline/key_pool.py), [`app.py`](app.py) | `is_transient_server_error()` matches `502`/`503`/`504`/`unavailable`/`high demand`. In `app.py`, storyboard generation and stage wrappers use bounded retries (`max_retries=1` in `_generate_family_storyboard()` and `run_with_bounded_retry()`), falling back immediately to `split_narrative_into_shots()`, `analyze_reference_palette_local()`, or existing disk assets without blocking. |
| **Cloudflare / Auth `HTTP 401` (or `403`)** | [`pipeline/stage_keyframes.py`](pipeline/stage_keyframes.py), [`app.py`](app.py) | `call_cloudflare_image_api()` only retries `{429, 500, 502, 503, 504}`; `401` and other non-retryable `>= 400` responses raise `RuntimeError` immediately with `CLOUDFLARE_API_TOKEN` redacted (`_redact_token`). In `app.py`, `run_with_bounded_retry()` skips retries on `401`/`403`/`Unauthorized` and immediately invokes `fallback_fn`. |
| **Kaggle `QUEUED`, Quota, Upload, or Network Stalls** | [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py), [`pipeline/stage_shots.py`](pipeline/stage_shots.py), [`app.py`](app.py) | `has_kaggle_credentials()` accepts `KAGGLE_USERNAME`/`KAGGLE_KEY`, `KAGGLE_API_TOKEN`, `~/.kaggle/kaggle.json`, and `~/.kaggle/access_token` (with `OSError` guards). `run_wan22_on_kaggle()` enforces `timeout_s=1800.0`, redacts secrets, and classifies failures (`kaggle_gpu_quota_exhausted`, `kaggle_auth_error`, `kaggle_timeout`, `kaggle_runtime_error`). `stage_shots.py` briefly retries transient network/socket failures (`kaggle_max_retries=2`, `1.5s`/`3.0s`) and falls back automatically per missing shot to FFmpeg Ken Burns `zoompan`. `app.py`'s interactive render path (`render_local_film_fast()`) renders directly on CPU without Kaggle polling. |
| **`stage_assemble.py` Pre-Flight Missing Artifacts** | [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) | `_build_shot_timeline()` checks every `outputs/shots/{shot_id}.mp4` and `outputs/narration/{shot_id}.wav` (falling back to `timings.json` `wav_path`) before invoking FFmpeg, raising an explicit `FileNotFoundError` and logging `status="error"` to `runs.jsonl`. `_resolve_music_file()` checks `find_selected_score()` → `fallback_score.wav` → `placeholder_drone.wav` before raising `FileNotFoundError`. |
| **Local Pillow Reference Conditioning** | [`app.py`](app.py) | Instead of blocking on remote Gemini Vision (`extract_reference_style_note()` uses `max_retries=0` when no pool is injected), `align_keyframe_to_reference()` transfers RGB channel statistics from uploaded `outputs/references/` photos into `outputs/references/aligned/{shot_id}.png` using pure Pillow (`ImageStat`, LUT `point()`, `Image.blend`), leaving `outputs/keyframes/*.png` untouched. |
| **FFmpeg & Audio Mixing Resilience** | [`pipeline/stage_narration.py`](pipeline/stage_narration.py), [`pipeline/stage_shots.py`](pipeline/stage_shots.py), [`pipeline/stage_radio_cut.py`](pipeline/stage_radio_cut.py), [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) | `ffprobe` is never called (WAVs use `wave`; MP4 durations parse `ffmpeg -i` stderr). Voice clips are RMS-normalized (`normalize_wav_loudness` to `-18.0 dBFS`) and passed through per-shot + bus `loudnorm=I=-16:TP=-1.5:LRA=7` prior to `sidechaincompress` ducking. Background music uses `-stream_loop -1` with explicit `-t` duration (preventing `aloop` truncation), falling back cleanly to FFmpeg-synthesized D-major/D-minor ambient WAVs (`fallback_score.wav` / `placeholder_drone.wav`) when no ACE-Step score is selected. |
