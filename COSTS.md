# Costs, Latency & Free-Tier Measurement (`COSTS.md`)

All measured figures below are computed directly from [`runs.jsonl`](runs.jsonl) across smoke tests, storyboard generation, and full 8-shot pipeline runs, paired with observed free-tier limits and commercial list-price equivalents.

---

## 1. Measured Latency & GPU Minutes per Stage (from `runs.jsonl`)

| Stage | Model / Tool | Fresh `ok` Calls | Cache Hits | Avg Fresh Latency | Total Fresh Time | Observed GPU Min | Logged Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `storyboard_gen` | `gemini-3.6-flash` / `gemini-3.8-flash` | 2 / 1 | 0 | **93.5 s** / **138.8 s** | 325.8 s | 0.0 | $0.0000 |
| `narration` (primary) | `gemini-3.8-flash-tts` | 25 | 32 | **14.5 s** | 362.3 s | 0.0 | $0.0000 |
| `narration` (fallback) | `gemini-3.8-flash-lite-tts` | 13 | 0 | **51.7 s** *(incl. 429 backoff)* | 672.5 s | 0.0 | $0.0000 |
| `refs` | `@cf/black-forest-labs/flux-2-klein-4b` | 3 | 2 | **21.7 s** | 65.0 s | 0.0 | $0.0090 |
| `keyframes` | `@cf/black-forest-labs/flux-2-klein-4b` | 19 | 6 | **15.4 s** | 291.8 s | 0.0 | $0.0570 |
| `shots` | `ffmpeg-zoompan` (local CPU) | 84 | 12 | **2.2 s** | 187.3 s | 0.0 | $0.0000 |
| `music` | `ffmpeg-ambient-pad` (local CPU) | 6 | 9 | **0.17 s** | 1.0 s | 0.0 | $0.0000 |
| `radio_cut` | `ffmpeg` (local CPU) | 2 | 0 | **5.2 s** | 10.4 s | 0.0 | $0.0000 |
| `assemble` (final MP4s) | `ffmpeg` (`16:9` + `9:16`, `loudnorm`, SRT) | 12 | 0 | **71.1 s** | 853.3 s | 0.0 | $0.0000 |

- **Cache Hit Speedup:** Cached shots resolve in **0.001 s – 0.010 s** (`runs.jsonl`), cutting single-shot re-run latency by >99% for unchanged stages.
- **Local GPU Minutes:** `0.0` (FFmpeg Ken Burns + ambient pad run on local CPU). Optional Kaggle `T4 x2` runners (`notebooks/kaggle_wan22_i2v.py`, `notebooks/kaggle_acestep_music.py`) log exact `gpu_minutes` into `kaggle_runs.jsonl` and merge into `runs.jsonl` via `pipeline.merge_logs`.

---

## 2. Free-Tier Limits Observed in Practice (Nov 2026)

| Provider / Model | Documented / Observed Free Limit | What Happened in Practice |
| --- | --- | --- |
| Google Gemini API (`gemini-3.8-flash`) | `20` requests/day (Free Tier) | Hit `429 RESOURCE_EXHAUSTED` and `503 UNAVAILABLE` spikes; mitigated via `ApiKeyPool` rotation + automatic failover to `gemini-3.6-flash`. |
| Google Gemini API (`gemini-3.8-flash-lite-tts`) | **`10` requests/day per project** (observed in `runs.jsonl` 429 payload) | Exhausted during repeated full-film tests; mitigated by SHA-256 caching so unchanged shots never re-call TTS. |
| Cloudflare Workers AI (`flux-2-klein-4b` / `flux-2-klein-9b`) | `10,000` Neurons/day (~50–170 images) | Reliable after fixing Windows TLS (`truststore`); ~10–20s per `1024x1024` image across both `flux-2-klein-4b` (`$0.003`/image) and `flux-2-klein-9b` (`$0.006`/image, used in final `storyboard.json`). |
| Kaggle (`GPU T4 x2`) | `30` GPU hours/week (phone-verified) | Optional upgrade path for Wan 2.2 (~12–20 GPU min for 8 shots at 480p) and ACE-Step 1.5 (~1–2 GPU min for 3 candidates). |

---

## 3. Single 8-Shot Film: Actual Spend vs. List-Price Equivalent

| Stage | Calls (8-Shot Film) | Actual Out-of-Pocket | Commercial List-Price Equivalent | Notes |
| --- | --- | ---: | ---: | --- |
| Storyboard (`Gemini Flash`) | 1 text call (~2k tokens) | $0.00 | ~$0.001 | Free Tier |
| Narration (`Gemini 3.8 TTS`) | 8 TTS calls (~60s audio) | $0.00 | ~$0.020 | Equivalent to commercial neural TTS (~$0.015–$0.03/min) |
| Ref Sheet + Keyframes (`FLUX.2 klein`) | 9 images (`1024x1024`) | $0.00 | **$0.027 (`4b`) / $0.054 (`9b`)** | `@cf/black-forest-labs/flux-2-klein-4b` (`9 × $0.003 = $0.027`) and `@cf/black-forest-labs/flux-2-klein-9b` (`9 × $0.006 = $0.054`, used in final `storyboard.json`) — both covered by Cloudflare's 10,000 free Neurons/day |
| Motion (`FFmpeg` / optional `Wan 2.2` T4) | 8 clips | $0.00 | $0.00 *(CPU)* / ~$0.18 *(rented T4 @ ~$0.55/hr for 20 min)* | Local Ken Burns default; Kaggle T4 free when used |
| Music (`FFmpeg` / optional `ACE-Step 1.5`) | 1 fallback / 3 candidates | $0.00 | $0.00 *(CPU)* / ~$0.02 *(rented T4 for 2 min)* | Open-weight local/Kaggle execution |
| Final Assembly (`FFmpeg`) | 2 exports (`16:9` + `9:16`) | $0.00 | $0.00 | Local CPU |
| **Total per 8-Shot Film** | **29 ops** | **$0.00** | **~$0.048 (`4b` CPU) / ~$0.075 (`9b` CPU) / ~$0.25 (with GPU video & music)** | vs. ~$2.50–$5.00+ using paid frontier video/music APIs (Omni Flash, Nano Banana, Lyria 3.5) |

---

## 4. Cost Controls Built Into the Pipeline
1. **Radio Cut Gate (`stage_radio_cut.py`):** Validates pacing, translation, and TTS timing before spending image or GPU cycles.
2. **Per-Shot SHA-256 Caching (`pipeline/cache.py`):** Editing 1 shot regenerates only that 1 shot, saving ~88% of API calls on single-shot iterations.
3. **480p Wan 2.2 Drafting + Local Ken Burns Fallback:** Guarantees a complete 60–90s film even when Kaggle GPU quota is exhausted.