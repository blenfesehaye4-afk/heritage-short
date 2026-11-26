# The Heritage Short

A reproducible, `storyboard.json`-driven AI short-film pipeline and single-screen Streamlit studio (**Heritage Short Studio**) that turns family memories into narrated short films in **English (`en`)**, **Amharic (`am`)**, or **Tigrigna (`ti`)**, exported in dual **16:9 (`1920x1080`)** and **9:16 (`1080x1920`)** MP4 formats with burned-in subtitles and a closing AI disclosure card.

---

## Prerequisites

- **Python 3.11+** (verified on `Python 3.13.7`)
- **FFmpeg** on `PATH` (verified on `ffmpeg version 9.0.2-essentials_build-www.gyan.dev`). Note: `ffprobe` is **not** used—WAV durations are measured with Python's standard `wave` module and video durations are parsed from `ffmpeg -i` stderr.
- **Git** (for cloning / managing the repository)
- **API keys in `.env`**:
  - **Google Gemini API key(s):** `GEMINI_API_KEYS` (comma-separated for automatic rotation on `429`) or single-key `GEMINI_API_KEY`
  - **Cloudflare Workers AI credentials:** `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`
- **Optional:**
  - **Kaggle credentials** (`KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, `KAGGLE_USERNAME` + `KAGGLE_KEY`, or `~/.kaggle/kaggle.json`) for remote Wan 2.2 image-to-video GPU clips via [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py) and [`notebooks/kaggle_wan22_i2v.py`](notebooks/kaggle_wan22_i2v.py). Without Kaggle GPU quota, `stage_shots.py` automatically falls back to local FFmpeg Ken Burns motion.
  - **`edge-tts`** (optional Python package) for neural offline/quota-fallback TTS voices (`am-ET-MekdesNeural` / `am-ET-AmehaNeural`) when Gemini TTS daily free-tier quota is exhausted; otherwise [`pipeline/stage_narration.py`](pipeline/stage_narration.py) falls back cleanly to duration-matched silent WAVs.

---

## Setup & Installation

### Windows (PowerShell)

```powershell
# Replace <REPO_URL> with your published Git remote (or run inside your existing checkout)
# git clone <REPO_URL> heritage-short
cd heritage-short

python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

Copy-Item .env.example .env
# Edit .env and add your GEMINI_API_KEYS, CLOUDFLARE_ACCOUNT_ID, and CLOUDFLARE_API_TOKEN
```

### macOS / Linux (Bash)

```bash
# Optional: clone from an existing local checkout (or your published Git remote)
# git clone /path/to/heritage-short heritage-short
cd heritage-short

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GEMINI_API_KEYS, CLOUDFLARE_ACCOUNT_ID, and CLOUDFLARE_API_TOKEN
```

Dependencies in [`requirements.txt`](requirements.txt): `google-genai`, `requests`, `jsonschema`, `python-dotenv`, `Pillow`, `pytest`, `streamlit`, `pydantic`, `truststore`.

---

## Environment Variables (`.env`)

[`pipeline/config.py`](pipeline/config.py) loads `.env` from the repository root via `python-dotenv` (`override=False`, so exported shell variables take precedence). Do **not** commit `.env`.

| Variable | Required | Used By | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEYS` | Yes (or `GEMINI_API_KEY`) | [`pipeline/key_pool.py`](pipeline/key_pool.py), [`pipeline/logger.py`](pipeline/logger.py) | Comma-separated Gemini API keys rotated automatically on HTTP `429` / `RESOURCE_EXHAUSTED`. |
| `GEMINI_API_KEY` | Optional fallback | [`pipeline/key_pool.py`](pipeline/key_pool.py), [`pipeline/logger.py`](pipeline/logger.py) | Single-key fallback read when `GEMINI_API_KEYS` is unset or empty. |
| `CLOUDFLARE_ACCOUNT_ID` | Yes (for keyframes/smoke) | [`pipeline/config.py`](pipeline/config.py) | Cloudflare account ID for Workers AI image generation (`FLUX.2` / `FLUX.1`). |
| `CLOUDFLARE_API_TOKEN` | Yes (for keyframes/smoke) | [`pipeline/config.py`](pipeline/config.py), [`pipeline/logger.py`](pipeline/logger.py) | Cloudflare API bearer token for Workers AI image generation and auth smoke check. |
| `KAGGLE_API_TOKEN` | Optional | [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py), [`pipeline/logger.py`](pipeline/logger.py) | Bearer token for Kaggle CLI/API (also auto-detected from `~/.kaggle/access_token`). |
| `KAGGLE_USERNAME` | Optional | [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py) | Legacy Kaggle username paired with `KAGGLE_KEY` (or `~/.kaggle/kaggle.json`). |
| `KAGGLE_KEY` | Optional | [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py), [`pipeline/logger.py`](pipeline/logger.py) | Legacy Kaggle API key paired with `KAGGLE_USERNAME`. |
| `KAGGLE_KERNEL_SLUG` | Optional | [`pipeline/config.py`](pipeline/config.py), [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py) | Override Wan 2.2 notebook slug (defaults to `bellyfy/heritage-short-wan-2-2-i2v`, or `<username>/heritage-short-wan-2-2-i2v` when `KAGGLE_USERNAME` is set). |
| `KAGGLE_DATASET_SLUG` | Optional | [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py) | Override keyframe upload dataset slug (defaults to `<owner>/heritage-short-keyframes`). |

---

## Running the Pipeline

### 1. Validate Contract & Run Provider Smoke Test

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pipeline.validate storyboard.json
.\.venv\Scripts\python.exe -m pipeline.smoke_test
```

```bash
# macOS / Linux (Bash)
python -m pipeline.validate storyboard.json
python -m pipeline.smoke_test
```

### 2. One-Command End-to-End Film Generation

```powershell
# Runs narration -> keyframes -> shots -> music -> assemble using storyboard.json
.\.venv\Scripts\python.exe -m pipeline.run_all storyboard.json
```

*(On macOS/Linux with `.venv` activated: `python -m pipeline.run_all storyboard.json`)*

### 3. CLI Flags & Individual Stage Commands

- **Resume from a specific stage** (`narration`, `keyframes`, `shots`, `music`, `assemble`):
  ```powershell
  .\.venv\Scripts\python.exe -m pipeline.run_all storyboard.json --from-stage shots
  ```
- **Render audio-only Radio Cut** (`outputs/final/radio_cut.mp4` + `outputs/final/radio_cut.srt`):
  ```powershell
  .\.venv\Scripts\python.exe -m pipeline.run_all storyboard.json --radio-only
  ```
- **Individual pipeline stage modules** (all default to `storyboard.json` if omitted):
  ```powershell
  .\.venv\Scripts\python.exe -m pipeline.stage_narration storyboard.json
  .\.venv\Scripts\python.exe -m pipeline.stage_radio_cut storyboard.json
  .\.venv\Scripts\python.exe -m pipeline.stage_keyframes storyboard.json --ref-candidates 4
  .\.venv\Scripts\python.exe -m pipeline.stage_shots storyboard.json
  .\.venv\Scripts\python.exe -m pipeline.stage_music storyboard.json
  .\.venv\Scripts\python.exe -m pipeline.stage_music storyboard.json --select-candidate 2 --selection-reason "Warmest krar phrasing under narration"
  .\.venv\Scripts\python.exe -m pipeline.stage_assemble storyboard.json
  .\.venv\Scripts\python.exe -m pipeline.merge_logs --runs-log runs.jsonl
  ```
- **Optional `Makefile` targets** (when GNU `make` is installed): `make validate`, `make smoke`, `make radio`, `make keyframes`, `make shots`, `make music`, `make merge-logs`, `make film`, `make ui`, `make test`.

---

## Launching the Streamlit Studio (`app.py`)

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m streamlit run app.py
```

```bash
# macOS / Linux (Bash)
streamlit run app.py
```

The single-screen UI ([`app.py`](app.py)) supports:
- Selecting **Narration Language** (`English`, `Amharic (አማርኛ)`, `Tigrigna (ትግርኛ)`) and **Voice Tone** (`Warm` → `Aoede`, `Calm` → `Kore`).
- Entering a new family narrative, backing up `storyboard.json` to `storyboard.bak.<timestamp>.json`, splitting/updating shots safely (falling back locally if Gemini returns `503`/`429`/`401`), and clearing stale `outputs/shots/*.mp4` + `outputs/final/*.mp4` without overwriting `outputs/narration/*.wav`, `outputs/keyframes/*.png`, or `outputs/music/*`.
- Uploading optional reference images (`png`, `jpg`, `jpeg`, `webp`) to `outputs/references/` and `outputs/refs/` with character role matching and a **Visual alignment strength** slider (`0.0`–`1.0`) that Pillow-blends color/tone into `outputs/references/aligned/`.
- Rendering `outputs/shots/shot_*.mp4` at neutral `1024x1024` (`24 fps`) via local FFmpeg Ken Burns, muxing narration + score + subtitles, exporting both `outputs/final/film_9x16.mp4` (`1080x1920`) and `outputs/final/film_16x9.mp4` (`1920x1080`), and offering a **Re-assemble current storyboard locally (no API calls)** action alongside preview/download controls.

> **Running without API keys / under free-tier quotas:** If you launch [`app.py`](app.py) without `.env` API keys configured (or hit provider quotas / `401`/`429`/`503` errors), storyboard splitting, narration synthesis (`edge-tts` or silent WAVs), keyframe reuse, ambient music, and local FFmpeg rendering degrade gracefully using built-in fallbacks instead of crashing. Adding your credentials to `.env` (see [`.env.example`](.env.example)) enables live Gemini storyboard/TTS and Cloudflare Workers AI FLUX.2 generation.

---

## Verifying Generated Outputs & Running Tests

After `pipeline.run_all` completes, check `outputs/final/`:

- `outputs/final/film_9x16.mp4` — Vertical `1080x1920` MP4 (H.264 / AAC, burned-in subtitles, 3.0s AI disclosure end card)
- `outputs/final/film_16x9.mp4` — Widescreen `1920x1080` MP4
- `outputs/final/subtitles.srt` — Timed SRT subtitle file
- `outputs/final/master_audio.wav` — Concatenated normalized narration + ducked music stereo master (`48000 Hz`)
- `outputs/final/radio_cut.mp4` & `outputs/final/radio_cut.srt` — Produced when running `--radio-only` / `stage_radio_cut`

Inspect stream dimensions and duration with FFmpeg:

```powershell
ffmpeg -i outputs\final\film_9x16.mp4
ffmpeg -i outputs\final\film_16x9.mp4
```

Run the test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Cost & Runtime Summary

- **Actual out-of-pocket spend:** **`$0.00`** per 8-shot film across Gemini API Free Tier, Cloudflare Workers AI (`10,000` free Neurons/day), local FFmpeg CPU rendering, and free Kaggle `T4 x2` quota (optional).
- **Commercial list-price equivalent:** **`~$0.048–$0.075`** per CPU-rendered 8-shot film (`~$0.048` using `@cf/black-forest-labs/flux-2-klein-4b` at `$0.003`/img; `~$0.075` = `$0.001` storyboard + `$0.020` TTS + `$0.054` for `9` `@cf/black-forest-labs/flux-2-klein-9b` images at `$0.006`/img), or **`~$0.25`** with rented T4 GPU minutes for Wan 2.2 + ACE-Step 1.5.
- **Caching speedup:** Per-shot SHA-256 sidecars resolve unchanged narration/keyframe/shot steps in **`0.001 s – 0.010 s`** (`runs.jsonl`).
- Full stage-by-stage telemetry and free-tier quotas are tracked in [`COSTS.md`](COSTS.md).

---

## Repository Directory Tree

```text
heritage-short/
├── .env.example                    # Template for required Gemini & Cloudflare API keys
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Dark-cinema Streamlit theme config
├── app.py                          # Single-screen Streamlit studio & fast local FFmpeg UI workflow
├── Makefile                        # Convenience shortcuts (validate, smoke, radio, film, ui, test)
├── requirements.txt                # Pinned Python dependencies
├── storyboard.json                 # Active 8-shot film contract (How My Parents Met, Amharic)
├── runs.jsonl                      # Append-only structured JSONL telemetry log (keys redacted)
├── schema/
│   └── storyboard.schema.json      # Strict JSON Schema Draft 2020-12 contract
├── pipeline/
│   ├── __init__.py
│   ├── config.py                   # .env loading, truststore SSL setup, canonical output paths, Kaggle slug defaults
│   ├── validate.py                 # Storyboard schema + unique shot ID validator
│   ├── key_pool.py                 # Thread-safe Gemini API key rotation & backoff on 429/503
│   ├── cache.py                    # SHA-256 content-addressed cache & sidecar verification
│   ├── logger.py                   # Thread-safe JSONL RunLogger with secret redaction
│   ├── kaggle_runner.py            # Wan 2.2 Kaggle runner, credential lookup, failure classifier
│   ├── smoke_test.py               # Live provider check (Gemini text/TTS, FFmpeg, Cloudflare AI)
│   ├── stage_narration.py          # Stage 1: Gemini TTS + loudness norm + edge-tts/silence fallback
│   ├── stage_radio_cut.py          # Optional audio-first MP4 + SRT pacing preview
│   ├── stage_keyframes.py          # Stage 2: Character sheet(s) & per-shot FLUX keyframes
│   ├── stage_shots.py              # Stage 3: Kaggle Wan 2.2 normalization or FFmpeg Ken Burns fallback
│   ├── stage_music.py              # Stage 4: Selected ACE-Step WAV or FFmpeg D-major ambient pad
│   ├── stage_assemble.py           # Stage 5: Voice loudnorm, ducking, SRT burn-in, end cards, 16:9 + 9:16 MP4s
│   ├── merge_logs.py               # Deduplicated merge of Kaggle GPU logs into runs.jsonl
│   └── run_all.py                  # One-command 5-stage orchestrator (--from-stage, --radio-only)
├── notebooks/
│   ├── kaggle_wan22_i2v.py         # Kaggle T4 x2 Wan 2.2 TI2V-5B motion clip generator
│   └── kaggle_acestep_music.py     # Kaggle ACE-Step 1.5 candidate score generator (3 seeds)
├── outputs/                        # Generated artifacts & SHA-256 sidecars (gitignored)
│   ├── narration/                  # shot_XX.wav, shot_XX.wav.meta.json, timings.json
│   ├── refs/                       # character_sheet.png (+ user_ref_*.png / ref_*.png)
│   ├── references/                 # UI-uploaded reference photos & Pillow-aligned/ keyframes
│   ├── keyframes/                  # shot_XX.png + sidecar metadata
│   ├── shots_wan/                  # Optional Kaggle Wan 2.2 MP4 clips
│   ├── shots/                      # Normalized 24fps shot_XX.mp4 clips + sidecars
│   ├── music/                      # score_cand_*.wav, score_selected.wav, fallback_score.wav
│   └── final/                      # film_16x9.mp4, film_9x16.mp4, subtitles.srt, master_audio.wav
├── tests/
│   ├── fixtures.py                 # Synthetic 3-shot storyboard fixture for isolated unit tests
│   ├── test_app_ui.py              # Schema sanitization, duration normalization, reference alignment, retry fallback
│   ├── test_assemble.py            # End-to-end assembly, SRT wrapping, end cards, dynamic disclosure, loudnorm
│   ├── test_core.py                # Paths, schema rejection, caching, key rotation, thread-safe logging
│   ├── test_kaggle_fallback.py     # Credential checks, slug defaults, transient retries, quota fallback
│   ├── test_keyframes.py           # FLUX.2 multipart / FLUX.1 JSON, matched character refs, cache invalidation
│   ├── test_narration.py           # PCM->WAV, TTS caching, language locks, loudness norm, quota fallback
│   └── test_shots_music_merge.py   # Ken Burns vs Wan 2.2, score candidate filtering, log deduplication
├── ARCHITECTURE.md                 # Deep-dive system topology, schemas, caching, resilience
├── DESIGN.md                       # Audience, viewing context, and user test revisions
├── ETHICS.md                       # Consent record and AI disclosure practices
├── EXPERIMENTS.md                  # Model/pipeline experiments
├── FAILURES.md                     # Logged production errors and mitigations
├── COSTS.md                        # Token, compute, and API cost tracking
└── REPORT.md                       # Final technical & evaluation report
```
