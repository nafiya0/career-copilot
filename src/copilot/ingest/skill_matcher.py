from dataclasses import dataclass
from pathlib import Path
import re
import yaml

from copilot.config import ROOT_DIR

DEFAULT_SKILLS_PATH = ROOT_DIR / "config" / "skills.yaml"


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    canonical: str
    category: str
    aliases: tuple[str, ...]
    lookaround_only: bool
    context_hints: tuple[str, ...]


def load_skills(skills_path: Path = DEFAULT_SKILLS_PATH) -> list[SkillSpec]:
    raw = yaml.safe_load(skills_path.read_text(encoding="utf-8")) or {}
    skills_map = raw.get("skills", {})
    specs: list[SkillSpec] = []
    for skill_id, cfg in skills_map.items():
        specs.append(
            SkillSpec(
                skill_id=skill_id,
                canonical=cfg["canonical"],
                category=cfg.get("category", "general"),
                aliases=tuple(cfg.get("aliases", [])),
                lookaround_only=bool(cfg.get("lookaround_only", False)),
                context_hints=tuple(cfg.get("context_hints", [])),
            )
        )
    return specs


def _build_alias_pattern(alias: str, lookaround_only: bool) -> re.Pattern[str]:
    escaped = re.escape(alias.strip().lower())
    if lookaround_only:
        # Avoid matching inside words, URLs/paths, or dotted identifiers like "c.py" or "r.d"
        pattern = rf"(?<![A-Za-z0-9_./+-]){escaped}(?![A-Za-z0-9_./+-])"
    else:
        pattern = rf"(?<![A-Za-z0-9_+]){escaped}(?![A-Za-z0-9_+])"
    return re.compile(pattern, flags=re.IGNORECASE)


def extract_skills(
    text: str,
    skills: list[SkillSpec] | None = None,
    *,
    require_context_for_ambiguous: bool = False,
) -> list[str]:
    """Return sorted canonical skill names matched deterministically in text."""
    if not text.strip():
        return []

    catalog = skills if skills is not None else load_skills()
    lower_text = text.lower()
    matched: set[str] = set()

    for spec in catalog:
        has_context = any(hint.lower() in lower_text for hint in spec.context_hints)
        if spec.lookaround_only and require_context_for_ambiguous and not has_context:
            continue

        for alias in spec.aliases:
            if _build_alias_pattern(alias, spec.lookaround_only).search(text):
                matched.add(spec.canonical)
                break

    return sorted(matched)