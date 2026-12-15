"""Step 4 tests: workspace Agent Skills (`skills/*/SKILL.md`)."""
from __future__ import annotations

from nbfc_assistant.skills_loader import REQUIRED_SKILLS, format_skills_for_prompt, load_skills


def test_required_skills_exist_and_load():
    skills = load_skills()
    for name in REQUIRED_SKILLS:
        assert name in skills
        assert skills[name].description
        assert skills[name].body


def test_skills_include_citation_signal_and_rbi_rules():
    prompt_text = format_skills_for_prompt()
    assert "policy_id" in prompt_text
    assert "compute_risk_signals" in prompt_text
    assert "HIGH" in prompt_text
    assert "RBI NBFC Fraud Risk Management Directions, 2026" in prompt_text
