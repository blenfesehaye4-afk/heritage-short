"""Shared synthetic storyboard fixture so tests stay independent of user-generated storyboard.json."""

from __future__ import annotations

import copy
from typing import Any

SAMPLE_3SHOT_STORYBOARD: dict[str, Any] = {
    "project": {
        "title": "The Heritage Short — Highland Morning (Smoke Test)",
        "language": "am",
        "target_aspect_ratios": ["16:9", "9:16"],
        "style_block": "Warm 35mm celluloid cinematography, golden-hour Ethiopian highland light, natural film grain.",
        "character_sheet_prompt": "Front and three-quarter portrait sheet of Selam, an Ethiopian elder woman in a white netela shawl.",
        "narrator_voice": "Charon",
        "narrator_style": "Warm, reverent, unhurried oral storyteller with intimate studio presence.",
        "narrator_pacing": "Measured, contemplative, leaving gentle pauses between phrases.",
        "end_card_text": "Rooted in memory. Carried forward.",
    },
    "music": {
        "caption": "Gentle acoustic krar and washed masinko drone, reflective and warm.",
        "bpm": 72,
        "key": "D minor",
        "duration_s": 20,
        "instrumental": True,
        "candidates_seeds": [101, 202, 303],
    },
    "shots": [
        {
            "id": "shot_01",
            "reason": "Establish the misty Ethiopian highland valley at dawn.",
            "duration_s": 6,
            "shot_type": "establishing_wide",
            "image_prompt": "Terraced green Ethiopian highlands at sunrise with golden mist.",
            "motion_prompt": "Slow aerial drift forward through morning mist.",
            "seed": 4101,
            "narration_text": "በማለዳው ጭጋግ ውስጥ የተራራው ትዝታ ይነሳል።",
            "subtitle_en": "In the morning mist, the memory of the highlands awakens.",
            "image_model": "@cf/black-forest-labs/flux-2-klein-4b",
            "use_reference": False,
        },
        {
            "id": "shot_02",
            "reason": "Introduce Selam preparing the traditional coffee ceremony.",
            "duration_s": 6,
            "shot_type": "medium_close_up",
            "image_prompt": "Selam seated beside a clay brazier roasting green coffee beans.",
            "motion_prompt": "Subtle handheld push-in as aromatic smoke drifts upward.",
            "seed": 4102,
            "narration_text": "እሳቱ ሲነድ የአያቶቻችን ድምፅ በዝምታ ይመለሳል።",
            "subtitle_en": "As the embers glow, our elders' voices return in quiet warmth.",
            "image_model": "@cf/black-forest-labs/flux-2-klein-4b",
            "use_reference": True,
        },
        {
            "id": "shot_03",
            "reason": "Close with an intimate detail of shared heritage.",
            "duration_s": 6,
            "shot_type": "close_up",
            "image_prompt": "Close-up of Selam's hands pouring steaming coffee from a clay jebena.",
            "motion_prompt": "Gentle locked-off frame with delicate steam rising.",
            "seed": 4103,
            "narration_text": "አንድ ሲኒ ቡና፣ ትውልድን ከትውልድ የሚያገናኝ ቃል ኪዳን ነው።",
            "subtitle_en": "A single cup of coffee is a covenant linking one generation to the next.",
            "image_model": "@cf/black-forest-labs/flux-2-klein-4b",
            "use_reference": True,
        },
    ],
}


def get_sample_storyboard() -> dict[str, Any]:
    """Return a deep copy of the canonical 3-shot test storyboard."""
    return copy.deepcopy(SAMPLE_3SHOT_STORYBOARD)
