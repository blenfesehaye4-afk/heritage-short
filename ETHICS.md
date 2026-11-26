# Ethics, Consent, Labelling & Licences (`ETHICS.md`)

## 1. Core Ethical Principles
**The Heritage Short** turns personal and family cultural memories into short illustrated narrated films. Because family stories involve real people and cultural heritage, the pipeline enforces four safeguards:

1. **Informed Consent Before Generation:** No real person's name, recognizable face/likeness, or voice may be generated, cloned, or depicted without documented permission from that person (or their parent/legal guardian for minors).
2. **No Voice Cloning Without Consent:** Narration uses standard prebuilt Gemini voices (`Aoede`, `Kore`, `Charon`) rather than cloned family voices.
3. **Style Without Impersonation:** Prompts describe visual qualities (warm 35mm golden-hour lighting, film grain, ochre/terracotta palette) rather than naming living artists.
4. **Private Data Minimization:** Because free-tier API endpoints may retain or train on submitted inputs, real full names, addresses, and private family photos are kept out of prompts and API calls.

## 2. In-App Consent Gate
In [`app.py`](app.py), the **Create My Family Film** button remains disabled until the user explicitly checks:
> *"I confirm I have permission from or for any real person mentioned or depicted in this story."*

## 3. Consent Record Log

| Story / Character Reference | Relationship / Subject | Media Covered (Likeness / Name / Story) | Consent Status | Recorded By & Date | Notes |
| --- | --- | --- | --- | --- | --- |
| *How My Parents Met* (Younger stylized character inspired by my father) | Father | Story narrative & stylized likeness (no real name published, no voice cloning) | **Granted (Verbal)** | Blen F. Neguse · Nov 25, 2026 | Direct verbal permission obtained prior to generating character sheet, keyframes, or video clips; right to revoke/edit confirmed. |
| *How My Parents Met* (Younger stylized character inspired by my mother) | Mother | Story narrative & stylized likeness (no real name published, no voice cloning) | **Granted (Verbal)** | Blen F. Neguse · Nov 25, 2026 | Direct verbal permission obtained prior to generating character sheet, keyframes, or video clips; right to revoke/edit confirmed. |
| *How My Parents Met* (Paternal grandmother & uncle — secondary characters) | Grandmother (deceased) & Uncle | Story narrative (stylized, non-photorealistic background characters) | **Family-approved (Verbal via parents)** | Blen F. Neguse · Nov 25, 2026 | Depicted respectfully as stylized illustrated characters; no personal photos or real names used. |

## 4. AI Labelling & Provenance Plan
- **In-Film End Card:** Every assembled export (`film_16x9.mp4` and `film_9x16.mp4`) includes a 3.0-second visible closing end card generated dynamically by `build_disclosure_line()` in [`pipeline/stage_assemble.py`](pipeline/stage_assemble.py) (e.g., *"Made with AI: Gemini & FLUX"* when using local FFmpeg Ken Burns and ambient fallback, dynamically adding *Wan 2.2* and/or *ACE-Step* when used).
- **Platform Disclosure:** When publishing the film publicly (YouTube, TikTok, or Meta/LinkedIn), the platform's native **"Altered or synthetic / AI-generated content"** disclosure toggle is switched ON, and the post text explicitly notes that the film was built with an AI pipeline.
- **Provenance Metadata:** No watermarks or provenance metadata (e.g., SynthID, C2PA) are stripped from generated outputs.

## 5. Model & Output Licences

| Stage | Model / Tool | Provider / Host | Licence / Terms | Output Usage |
| --- | --- | --- | --- | --- |
| Script & Storyboard | `gemini-3.8-flash` / `3.6-flash` | Google Gemini API (Free Tier) | Gemini API Terms of Service | Permitted for personal/educational sharing; free-tier prompts may be used by Google to improve models. |
| Narration (TTS) | `gemini-3.8-flash-tts` / `lite-tts` | Google Gemini API (Free Tier) | Gemini API Terms of Service | Prebuilt voices only; no voice cloning. |
| Keyframes | `@cf/black-forest-labs/flux-2-klein-4b`, `@cf/black-forest-labs/flux-2-klein-9b` | Cloudflare Workers AI | Black Forest Labs / Cloudflare Workers AI Terms | Outputs usable for project and public sharing under model terms. |
| Moving Shots (GPU) | `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Kaggle (`T4 x2`) | Apache 2.0 | Open weights; outputs usable commercially and non-commercially. |
| Music Score (GPU) | `ACE-Step/Ace-Step1.5` | Kaggle (`T4`) | Open weights (Apache 2.0) | Outputs usable commercially and non-commercially. |
| Assembly & Fallback | `FFmpeg` (`libx264`, `aac`, `loudnorm`) | Local CPU | LGPL / GPL (CLI binary) | Generated media outputs belong to the creator. |

## 6. Secrets & Data Retention
- Secrets (`.env`) are strictly excluded via `.gitignore` and scrubbed automatically from all logs and exceptions by [`pipeline/key_pool.py`](pipeline/key_pool.py) and [`pipeline/logger.py`](pipeline/logger.py).