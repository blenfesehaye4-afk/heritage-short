# Project Report — The Heritage Short (`REPORT.md`)

## 1. What I Set Out to Make & For Whom
**The Heritage Short** is a reproducible, `storyboard.json`-driven AI short-film studio built to turn a real family memory—***How My Parents Met***—into a 60–90 second narrated short film exported in both **vertical (`9:16`, `1080x1920`)** and **widescreen (`16:9`, `1920x1080`)**, with English subtitles, an original score ducked under narration, and a visible AI-disclosure end card.

- **Audience:** My parents, immediate family, and Ethiopian diaspora relatives watching vertically on WhatsApp/Telegram/TikTok (`9:16`) or together on desktop/TV (`16:9`), plus technical reviewers inspecting the pipeline repository.
- **Intended Feeling:** Warmth, quiet gratitude, and emotional recognition of how filial duty—a son honoring his ailing mother's final wish—unexpectedly turned into genuine love and the beginning of our family.
- **Repository & Reproducibility:** Every stage (`narration`, `keyframes`, `shots`, `music`, `assemble`) reads [`storyboard.json`](storyboard.json) validated against [`schema/storyboard.schema.json`](schema/storyboard.schema.json), caches artifacts per `(stage, shot_id)` via SHA-256 `.meta.json` sidecars, logs every call to [`runs.jsonl`](runs.jsonl), and runs end to end from a clean clone via `make film` (or `python -m pipeline.run_all`).

---

## 2. What I Learned From My Audience
Audience intent, viewing contexts, and shot-by-shot rationale were defined in [`DESIGN.md`](DESIGN.md) before full visual generation. Both required user tests—**User Test #1 (Radio Cut, 3+ reviewers)** and **User Test #2 (Near-Final Cut, 3+ reviewers)**—are logged in [`DESIGN.md`](DESIGN.md).

- **Key Audience Takeaways & Storyboard Changes:**
  - In User Test #1 (`radio_cut.mp4`), Sister 1 felt the initial narration sounded slightly stiff and scripted while Sister 2 and Brother 1 confirmed the 8-shot story arc and urged authentic visuals, prompting warmer `narrator_style`/`narrator_pacing` cues and tighter spoken lines in `storyboard.json`. In User Test #2 (`film_9x16.mp4` and `film_16x9.mp4`), Sister 1 confirmed the revised narration felt natural and Brother 1 praised the emotional ending, whereas Sister 2 objected to inconsistent faces and framing—driving us to replace the split-screen reference sheet with a solo Father reference, turn off `use_reference` on Mother's solo shot (`shot_06`), strip aspect-ratio prompt pollution in `pipeline/stage_keyframes.py`, upgrade keyframes to `flux-2-klein-9b`, add subtle cross-shot fades and dynamic end-card text wrapping in `pipeline/stage_assemble.py`, and move `9:16` subtitles to `FontSize=7, MarginV=26`.
- **Technical Screening Fixes Verified:** Measuring rendered frames with Pillow revealed that `libass`'s virtual `384x288` canvas caused `FontSize=20, MarginV=140` subtitles to land at 49% height over faces on `1080x1920`; recalibrating `stage_assemble.py` to `FontSize=7, MarginV=26` placed subtitles cleanly in the 87–91% lower safe band (`EXPERIMENTS.md` #4).

---

## 3. The Hardest Problem & How I Solved It
The hardest problem was **keeping a multi-provider free-tier pipeline reliable across strict daily quotas, undocumented API schema quirks, and visual character consistency**.

1. **Free-Tier Quota Cascades & API Mismatches (`FAILURES.md` #1–#5):**
   - `gemini-3.8-flash` hit `503 UNAVAILABLE` and `429 RESOURCE_EXHAUSTED` (20 req/day), while `gemini-3.8-flash-lite-tts` enforced a strict **10 requests/day** free-tier limit (`runs.jsonl`, `19:17:00` & `20:51:19`).
   - `google-genai==3.6.1` defaulted to `v1`, rejecting `speechMetadata` and `speechConfig` with `400 INVALID_ARGUMENT`, and `requests` failed Windows TLS verification against Cloudflare (`SSLCertVerificationError`).
   - **Solution:** Built [`pipeline/key_pool.py`](pipeline/key_pool.py) (`ApiKeyPool`) for automatic multi-key rotation with exponential backoff and secret redaction, wired model failover (`gemini-3.8-flash` → `3.7-flash` → `3.6-flash` and `3.8-flash-tts` → `3.8-flash-lite-tts`), pinned `v1beta` in `stage_narration.py`, injected Windows root certs via `truststore.inject_into_ssl()` in `pipeline/config.py`, and paired every stage with SHA-256 caching (`pipeline/cache.py`) so quota retries never re-pay for completed shots.
2. **Character Consistency & Motion Reliability:**
   - Early experiments showed that a split-screen dual-character reference sheet confused FLUX.2 on solo shots, and Kaggle GPU quotas/timeouts could block video generation.
   - **Solution:** Conditioned protagonist shots on a dedicated `character_sheet.png` via FLUX.2 `multipart/form-data` (`input_image_0`), built [`pipeline/kaggle_runner.py`](pipeline/kaggle_runner.py) to classify Kaggle GPU quota/auth/timeout errors and fall back cleanly per-shot to 24 fps FFmpeg Ken Burns clips, and verified every failure path with automated `pytest` suites (`tests/`).

---

## 4. Suggested Practices Tested Honestly

### (a) One Suggested Practice That Beat My Instinct
**Strict `storyboard.json` contract + per-shot SHA-256 caching + audio-first Radio Cut (`stage_radio_cut.py`).**  
My initial instinct on an 8-shot film was to wire stages together in one script and simply re-run everything after edits. Separating stages around a validated JSON contract and writing `.meta.json` SHA-256 sidecars paid off immediately: when `429` free-tier limits hit (`runs.jsonl`), cached stages resolved in `0.001–0.010s` (`cache_hit=true`, `19` cache hits logged), and editing `shot_01` at `18:33:10` regenerated **only** `shot_01` while skipping every unchanged narration and keyframe call.

### (b) One Suggested Practice That Did Not Beat My Instinct
**Passing a strict schema directly to LLM structured output and trusting standard SRT `ForceStyle` sizing for vertical video.**  
Passing the Draft 2020-12 JSON Schema / Pydantic model directly to Gemini's `response_schema` failed twice in `runs.jsonl` (`18:46:28` rejecting `exclusiveMinimum`; `18:49:56` rejecting `additional_properties` with `400 INVALID_ARGUMENT`). Similarly, standard SRT `FontSize=20, MarginV=140` settings broke on `1080x1920` because `libass` scales from `PlayResY=288`. In both cases, empirical inspection—building `_sanitize_schema_for_gemini` alongside strict local validation, and measuring rendered subtitle bounding boxes with Pillow—was required to make the practice work.

---

## 5. Raising the Ceiling: Curiosity Beyond the Floor
Rather than stopping at a CLI script, I pushed further in three concrete directions that produced measurable insights:

1. **A Family-Friendly Web Studio (`app.py` + `.streamlit/config.toml`):**
   - Built **Heritage Short Studio**, a single-screen dark-cinema Streamlit app where a non-coding relative can write a 3–5 sentence family memory, choose Language (`Amharic`, `Tigrinya`, `English`) and Voice Tone (`Warm`→`Aoede`, `Calm`→`Kore`), optionally upload reference photos (conditioned locally via Pillow palette transfer `analyze_reference_palette_local` / `align_keyframe_to_reference`, with an optional Gemini Vision helper `extract_reference_style_note` for lighting/fabric aesthetics without biometric claims), confirm the mandatory `ETHICS.md` consent checkbox, and generate/download both `9:16` and `16:9` MP4s.
   - **What it taught me:** Turning a CLI pipeline into a tool for non-technical relatives exposed real UX failure modes—specifically accidental double-clicks mid-render (solved via explicit `is_rendering` click-blocking CSS + ETA banners), out-of-range LLM shot durations (solved via `_normalize_storyboard_durations` clamping films into `64–78s`), and transparent motion provenance badges (`Wan 2.2` vs. `FFmpeg Fallback`).
2. **Multi-Language Testing (`Amharic`, `Tigrinya`, `English`):**
   - Tested Ge'ez-script narration across both **Amharic (`am`)** (`runs.jsonl`, `18:57:18`–`19:07:13`, 8/8 shots assembled to `65.14s`) and **Tigrinya (`ti`)** (`19:11:36`–`19:17:00`, 6/8 shots synthesized before hitting the 10 req/day `gemini-3.8-flash-lite-tts` cap).
   - **What it taught me:** Gemini 3.8 TTS handles Ge'ez script cleanly when delivery cues are isolated in `SpeechMetadata(style=...)` on `v1beta` (`EXPERIMENTS.md` #1–#2), but keeping spoken lines to 10–14 words per shot is critical so narration stays inside the 60–90s film budget without rushing.
3. **Automated Kaggle Failover & Full Unit Test Suite (`pipeline/kaggle_runner.py`, `tests/`):**
   - Engineered structured Kaggle error classification (`kaggle_gpu_quota_exhausted`, `kaggle_auth_error`, `kaggle_timeout`, `kaggle_partial_output`) with secret redaction and 7 `test_*.py` suites in `tests/` (plus shared synthetic helper `tests/fixtures.py`) covering schema validation, caching, key rotation, Cloudflare multipart payloads, Kaggle partial fallbacks, and end-to-end FFmpeg assembly.

---

## 6. Ethics, Costs & What I Would Build Next
- **Ethics & Consent ([`ETHICS.md`](ETHICS.md)):** Verbal consent recorded prior to generation for living family subjects, no voice cloning, model/output licences audited, and a permanent 3.0s AI-disclosure end card + platform AI label.
- **Measured Costs ([`COSTS.md`](COSTS.md)):** `$0.00` out-of-pocket on free tiers (~`$0.048` list-price equivalent per 8-shot local CPU film; ~`$0.25` equivalent if renting T4 GPU minutes for Wan 2.2 and ACE-Step 1.5).
- **What I Would Build Next:**
  1. **True Face-Identity LoRA & IP-Adapter Conditioning:** Pair the existing per-character reference routing (`characters` in `storyboard.json`) with per-person LoRA or IP-Adapter tuning so multi-person family stories preserve exact facial identity across shots without cross-bleeding.
  2. **Beat-Synchronized Editing:** Detect musical beats/downbeats in the ACE-Step 1.5 score (e.g., via `librosa`) and snap shot transitions to bar boundaries.
  3. **Automated Blind Quality Benchmarking:** Add a CLI benchmark command that renders the same shot across `flux-2-klein-4b`, `flux-2-klein-9b`, and Wan 2.2 vs. Ken Burns, logging latency, file size, and human preference votes into a shared evaluation report.