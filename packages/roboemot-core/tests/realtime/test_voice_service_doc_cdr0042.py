"""CDR-0042, the documents: the design doc's rule 3 of "The shared decision" says the service lowers
and holds its reply while the person talks and ``cut`` comes with the new answer, and it has a step
9c section.
"""

from __future__ import annotations

import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[4] / "docs" / "specs" / "2026-12-18-voice-service-design.md"


def test_the_design_doc_has_a_step_9c_section_and_the_new_rule_3():
    lines = DOC.read_text(encoding="utf-8").splitlines()
    assert any(re.match(r"^#{2,4} .*\b9c\b", line) for line in lines)
    rule = next(line for line in lines if line.startswith("3. **The service finds turn ends"))
    assert "cut" in rule and "hold" in rule and "lower" in rule
