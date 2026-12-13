from __future__ import annotations

import re

from app.nlp.entity_extraction import extract_numbers


def assess(rating: int, corrected: str, generated: str, evidence_texts: list[str]) -> tuple[bool, list[str]]:
    """Returns (quality_ok, notes). A correction may only add numbers that exist in the verified evidence."""
    notes: list[str] = []
    text = (corrected or "").strip()
    if text:
        if len(text) < 3 or len(text) > 1500:
            notes.append("correction_length_out_of_range")
        if re.search(r"https?://|<script|ignore (all )?previous", text, re.I):
            notes.append("correction_suspicious_content")
        ev = [(n.value, n.unit) for t in evidence_texts for n in extract_numbers(t)]
        for n in extract_numbers(text):
            if (n.value, n.unit) not in ev:
                notes.append(f"correction_number_not_in_verified_evidence:{n.raw}")
    elif rating <= 3:
        notes.append("low_rating_without_correction_not_trainable")
    return (not notes), notes
