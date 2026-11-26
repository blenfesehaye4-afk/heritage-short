# Design & User Testing (`DESIGN.md`)

## 1. Target Audience
- **Primary Audience:** My parents, my sisters and brother, and our extended family—people who grew up hearing bits and pieces of this story and can now watch it and share it in our family chats.
- **Secondary Audience:** Peers and reviewers evaluating how a real personal memory can be turned into a reproducible, code-driven short film.

## 2. Viewing Context (Where They Watch)
1. **Phone First (`9:16` Vertical — `1080x1920`):** Shared in family WhatsApp and Telegram groups and posted on TikTok/Reels, where people watch upright on a small screen and need clean subtitles that do not block faces.
2. **Together on a Larger Screen (`16:9` Widescreen — `1920x1080`):** Watched on a laptop or TV with family, or posted on YouTube.

## 3. Emotional & Narrative Intent
- **The Memory (*How My Parents Met*):** This is the story of how our family actually started. When my father was young, love was the last thing on his mind—he just wanted to work hard and lift his family's life. Marriage only entered the picture because of his mother's dying wish to see him married. You cannot say no to your mother's last wish, so he set his own plans aside and sat through match after match, willing to marry whoever would make his family happy. Then, on an ordinary afternoon walk through the village with his brother, he stopped mid-step when he saw a young woman sweeping her family's compound. In one moment, a promise he made out of love for his mother turned into choosing the person he actually wanted to spend his life with—my mother.
- **How It Should Feel:** Honest, personal, and close to home—like someone in the living room telling a story they have carried for years, not a dramatic movie trailer or an over-polished AI demo.
- **What the Audience Should Walk Away With:** Pride and warmth in our parents' story—the realization that what started as a heavy promise my father made for his mother unexpectedly became a real love story and the beginning of all of us.
- **Pacing:** 60–90 seconds across 8 shots (plus a 3-second AI end card), with `0.35s` breath pauses between spoken lines so the turning points—his mother's wish, stopping on the village path, and seeing my mother for the first time—have room to breathe.

## 4. Shot-by-Shot Design Rationale (from `storyboard.json`)

| Shot | Shot Type | Duration | Why This Shot Exists in the Story |
| --- | --- | ---: | --- |
| `shot_01` | `medium_shot` | 8.0s | Grounds who my father was before anything happened: young, serious, and focused solely on working hard to change his family's life. |
| `shot_02` | `medium_close_up` | 9.0s | Shows the emotional turning point—sitting beside his ailing mother and hearing her one final wish to see him married. |
| `shot_03` | `close_up` | 8.0s | Holds on his face alone so the viewer feels the weight of putting his own dreams aside because he could not refuse her. |
| `shot_04` | `medium_wide` | 9.0s | Shows the stretch of arranged introductions where he goes along respectfully, detached and doing it purely for his family. |
| `shot_05` | `medium_shot` | 8.0s | Shifts the energy to an ordinary afternoon walk with his brother—creating the beat right before everything changes. |
| `shot_06` | `medium_shot` | 9.0s | Introduces my mother on her own terms for the first time, caught naturally in an everyday moment sweeping the compound yard. |
| `shot_07` | `close_up` | 9.0s | Returns to my father's reaction—the exact moment obligation disappears and he knows she is the one. |
| `shot_08` | `medium_wide` | 10.0s | Brings both of them together with family blessing, closing the circle from his mother's promise to the beginning of our family. |

---

## 5. User Test #1 — Radio Cut (3 Family Reviewers)
- **Artifact Tested:** `outputs/final/radio_cut.mp4` (narration over ambient music on a black screen with English subtitles).
- **Goal:** Check whether the voice, pacing, and emotional arc felt true to our parents' story before spending time and quota on visuals.

| Reviewer (Anonymized) | Listening Context | What They Said | What Changed in `storyboard.json` / Code |
| --- | --- | --- | --- |
| **Sister 1** | Phone | Said the narration sounded a bit unrealistic and slightly stiff/scripted rather than like a real person telling our family's story. | Reworked narration delivery settings (`narrator_style`, `narrator_pacing`) and tightened spoken lines in `storyboard.json` so the voice sounded warmer and more natural, then regenerated narration. |
| **Sister 2** | Phone | Listened through the full audio draft and followed the storyline clearly; noted that the real test would be whether the visuals felt authentic to the memory. | Kept the 8-shot story order and `0.35s` breath gaps, and prioritized visual fidelity and character consistency in Phase 2. |
| **Brother 1** | Phone | Said he liked the story flow and tone, and felt it captured the heart of how our parents met. | Kept the overall narrative structure, pacing, and closing line intact. |

---

## 6. User Test #2 — Near-Final Cut (3 Family Reviewers)
- **Artifacts Tested:** `outputs/final/film_9x16.mp4` (vertical phone cut) and `outputs/final/film_16x9.mp4` (widescreen cut).
- **Goal:** Test whether the generated visuals, character consistency, updated narration, music ducking, and subtitles held together as a finished short film.

| Reviewer (Anonymized) | Device / Format | What They Said | What Changed Before Final Export |
| --- | --- | --- | --- |
| **Sister 1** | Phone (`9:16`) | Reviewed the updated cut and confirmed the revised narration sounded much more realistic and natural than the early radio cut. | Locked the updated narration track and kept `sidechaincompress` music ducking so the voice stayed clear throughout. |
| **Sister 2** | Phone (`9:16`) | Did not like the generated images—the faces and framing looked off and inconsistent across shots, pulling her out of the story. | Fixed the root causes in code and `storyboard.json`: replaced the confusing dual split-screen character sheet with a clean solo reference sheet for Father, turned off `use_reference` on Mother's solo shot (`shot_06`), removed aspect-ratio text pollution in `pipeline/stage_keyframes.py`, upgraded keyframes to `flux-2-klein-9b`, and recalibrated `9:16` subtitles (`FontSize=7, MarginV=26`) so text no longer covered faces. |
| **Brother 1** | Laptop (`16:9`) & Phone (`9:16`) | Liked the finished video and emotional ending across both formats. | Added subtle fade transitions between shots and dynamic text wrapping on the AI end card in `pipeline/stage_assemble.py`, then re-exported both final MP4s. |