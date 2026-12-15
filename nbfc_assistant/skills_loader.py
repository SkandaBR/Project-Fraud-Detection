"""Workspace Agent Skills loader (`skills/*/SKILL.md`)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from nbfc_assistant import config

REQUIRED_SKILLS = (
    "triage-review",
    "investigate-transaction",
    "write-case-note",
    "escalation-and-reporting",
)


@dataclass(frozen=True)
class AgentSkill:
    name: str
    description: str
    body: str
    path: Path


def _parse_skill(path: Path) -> AgentSkill:
    raw = path.read_text(encoding="utf-8")
    name = path.parent.name
    desc = ""
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            header, body = parts[1], parts[2].strip()
            for line in header.splitlines():
                if line.startswith("name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("description:"):
                    desc = line.split(":", 1)[1].strip()
    return AgentSkill(name=name, description=desc, body=body.strip(), path=path)


def load_skills(skills_dir: Optional[Path] = None) -> Dict[str, AgentSkill]:
    """Load all workspace SKILL.md files keyed by skill name."""
    root = Path(skills_dir or config.SKILLS_DIR)
    loaded: Dict[str, AgentSkill] = {}
    if not root.exists():
        return loaded
    for skill_md in sorted(root.glob("*/SKILL.md")):
        sk = _parse_skill(skill_md)
        loaded[sk.name] = sk
    return loaded


def format_skills_for_prompt(skill_names: Optional[List[str]] = None, skills_dir: Optional[Path] = None) -> str:
    skills = load_skills(skills_dir)
    selected = [skills[n] for n in (skill_names or list(skills.keys())) if n in skills]
    sections = [f"## Skill: {s.name}\n{s.body}" for s in selected]
    return "\n\n".join(sections)
