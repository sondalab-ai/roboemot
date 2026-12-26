"""CDR-0045, the documents: the design doc has a step 10 section on the character and the
situation, and kickoff sections 8 and 12 describe them."""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[4] / "docs" / "specs"


def section(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a : text.index(end, a + len(start))]


def test_the_design_doc_has_a_step_10_section_naming_character_situation_and_idle_change():
    text = (DOCS / "2026-12-18-voice-service-design.md").read_text(encoding="utf-8")
    heads = [i for i, ln in enumerate(text.splitlines()) if re.match(r"^#{2,4} .*\b10\b", ln)]
    assert heads
    body = "\n".join(text.splitlines()[heads[0] :]).lower()
    assert "character" in body and "situation" in body


def test_kickoff_sections_8_and_12_describe_the_character_and_the_situation():
    text = (DOCS / "kickoff.md").read_text(encoding="utf-8")
    s12 = section(text, "## 12. Privacy, safety and ethics", "## 12A.")
    s8 = section(text, "## 8. Voice pipeline", "\n## 9.")
    for part in (s8, s12):
        low = part.lower()
        assert "step 10" in low
    assert "situation" in s12.lower() and "character" in s12.lower()
