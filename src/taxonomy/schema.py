"""Frontmatter parsing and schema validation for SKILL.md files."""

import hashlib
import re
from pathlib import Path
from typing import Optional
import yaml

from taxonomy.models import SkillMetadata
from taxonomy.security import (
    MAX_FRONTMATTER_BYTES,
    MAX_SKILL_FILE_BYTES,
    SecurityValidationError,
    check_yaml_bomb,
    safe_resolve_skill_path,
)

FRONTMATTER_REGEX = re.compile(r"^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_TRIGGER_HEADING_RE = re.compile(
    r"^#{1,3}\s+(?!.*\b(?:not|avoid|never|skip)\b)"
    r"(?:when\s+to\s+(?:use|apply)|use\s+when|triggers?|voice\s+triggers?|when\s+this\s+applies|"
    r"scope|purpose|core\s+pattern|overview)\b.*$",
    re.IGNORECASE,
)
_PREAMBLE_HEADING_RE = re.compile(
    r"^#{1,6}\s+.*(?:shared\s+preamble|preamble\s*\(run\s+first\)|askuserquestion|completion\s+status)\b",
    re.IGNORECASE,
)
_NEGATIVE_HEADING_RE = re.compile(
    r"^#{1,6}\s+.*\b(?:when\s+not\s+to|not\s+to\s+use|anti[\s-]?patterns?|avoid|never\s+use|does\s+not\s+do|not\s+for)\b",
    re.IGNORECASE,
)
_ANY_HEADING_RE = re.compile(r"^#{1,6}\s+")
_TRIGGER_LINE_RE = re.compile(
    r"\b(?:use\s+(?:this\s+(?:skill\s+)?)?when|use\s+for|when\s+to\s+use|activate\s+when|voice\s+triggers?|triggers?\s+on|fits\s+\")\b",
    re.IGNORECASE,
)
_NEGATIVE_TRIGGER_LINE_RE = re.compile(
    r"\b(?:do\s+not|don't|never|avoid)\s+use\b",
    re.IGNORECASE,
)


def extract_trigger_text(body: str, description: str = "", max_chars: int = 600) -> str:
    """Extract high-signal usage/trigger prose from a SKILL.md markdown body.

    Skips preamble boilerplate, code blocks, HTML comments, negative sections,
    and lines that merely duplicate the YAML frontmatter description.
    """
    if not body:
        return ""

    cleaned = _CODE_FENCE_RE.sub("", _HTML_COMMENT_RE.sub("", body))
    desc_norm = " ".join(description.lower().split())
    seen_norms = {desc_norm} if desc_norm else set()
    chunks: list[str] = []
    lines = cleaned.splitlines()

    def _add_chunk(raw_text: str) -> None:
        norm = " ".join(raw_text.lower().split())
        if not norm or norm in seen_norms:
            return
        if desc_norm and norm == desc_norm:
            return
        seen_norms.add(norm)
        chunks.append(raw_text.strip())

    # 1. Explicit positive When-to-Use / Triggers / Scope sections (skipping preambles)
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if _PREAMBLE_HEADING_RE.match(stripped):
            i += 1
            while i < len(lines) and not _ANY_HEADING_RE.match(lines[i].strip()):
                i += 1
            continue
        if _TRIGGER_HEADING_RE.match(stripped):
            i += 1
            sec: list[str] = []
            while i < len(lines) and not _ANY_HEADING_RE.match(lines[i].strip()):
                ln = lines[i].strip()
                if ln and not ln.startswith("<!--"):
                    sec.append(ln)
                i += 1
            if sec:
                _add_chunk(" ".join(sec)[:400])
        else:
            i += 1

    # 2. Inline explicit trigger cue lines ("Use when / Use for / Voice triggers") past preamble up to 4,500 chars
    joined_norm = " ".join(" ".join(chunks).lower().split())
    in_ignored_section = False
    for line in cleaned[:4500].splitlines():
        s = line.strip()
        if not s:
            continue
        if _ANY_HEADING_RE.match(s):
            in_ignored_section = bool(_NEGATIVE_HEADING_RE.match(s) or _PREAMBLE_HEADING_RE.match(s))
            continue
        if in_ignored_section or _NEGATIVE_TRIGGER_LINE_RE.search(s):
            continue
        if _TRIGGER_LINE_RE.search(s):
            norm_s = " ".join(s.lower().split())
            if norm_s not in seen_norms and norm_s not in joined_norm:
                _add_chunk(s)
                joined_norm = f"{joined_norm} {norm_s}".strip()

    joined = " ".join(chunks).strip()
    return joined[:max_chars]

# Ordinal trust hierarchy enforced by filesystem location; skills may self-downgrade, never self-escalate.
TRUST_LEVEL_RANK = {
    "community": 0,
    "workspace": 1,
    "user": 2,
    "builtin": 3,
}


def infer_trust_level(resolved_file: Path, skills_root: Optional[Path] = None) -> str:
    """Infer provenance trust level based on file system hierarchy."""
    parts = [p.lower() for p in resolved_file.parts]
    root_parts = [p.lower() for p in skills_root.parts] if skills_root else []

    if "builtin" in parts or "builtin" in root_parts:
        return "builtin"
    if ".taxonomy" in parts or ".agents" in parts:
        return "workspace"
    if (".gemini" in parts and "scratch" not in parts) or "skills" in parts:
        return "user"
    return "community"


def parse_skill_markdown(
    file_path: Path,
    skills_root: Optional[Path] = None,
) -> Optional[SkillMetadata]:
    """Parse a SKILL.md file, extracting frontmatter metadata.

    If skills_root is provided, enforces canonical path containment via safe_resolve_skill_path
    to block symlink escapes outside the root directory.
    Enforces maximum file size (MAX_SKILL_FILE_BYTES) and frontmatter size (MAX_FRONTMATTER_BYTES),
    protects against YAML bomb expansions, and gracefully returns None on corruption or violation.
    """
    try:
        if skills_root is not None:
            resolved_file = safe_resolve_skill_path(skills_root, file_path)
        else:
            resolved_file = file_path.resolve(strict=False)

        if not resolved_file.is_file():
            return None

        stat = resolved_file.stat()
        # Cap max skill file size to prevent memory exhaustion DoS
        if stat.st_size > MAX_SKILL_FILE_BYTES:
            return None

        text = resolved_file.read_text(encoding="utf-8")
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

        match = FRONTMATTER_REGEX.match(text)
        if not match:
            # Fallback: Check if file has minimal structure without frontmatter
            name = file_path.parent.name
            trust_lvl = infer_trust_level(resolved_file, skills_root)
            return SkillMetadata(
                name=name,
                description="Unclassified skill (no frontmatter)",
                category="general",
                path=resolved_file.parent,
                mtime=stat.st_mtime,
                version="1.0.0",
                content_hash=content_hash,
                trust_level=trust_lvl,
            )

        raw_yaml = match.group(1)
        # Cap frontmatter size to prevent oversized extraction
        if len(raw_yaml.encode("utf-8")) > MAX_FRONTMATTER_BYTES:
            return None

        # Guard against YAML entity expansion bombs (billion laughs in YAML)
        if check_yaml_bomb(raw_yaml):
            return None

        data = yaml.safe_load(raw_yaml)
        if not isinstance(data, dict):
            return None

        name = str(data.get("name") or file_path.parent.name).strip()
        description = str(data.get("description") or "").strip()
        category = str(data.get("category") or "general").strip()
        version = str(data.get("version") or "1.0.0").strip()

        # Provenance and Trust: filesystem boundary sets ceiling; frontmatter can downgrade, never escalate
        inferred_trust = infer_trust_level(resolved_file, skills_root)
        trust_level_declared = str(data.get("trust_level") or "").lower().strip()
        if (
            trust_level_declared in TRUST_LEVEL_RANK
            and TRUST_LEVEL_RANK[trust_level_declared] <= TRUST_LEVEL_RANK[inferred_trust]
        ):
            trust_level = trust_level_declared
        else:
            trust_level = inferred_trust

        provenance = str(data.get("provenance") or "").strip() or None

        # Supported agents
        sup_agents = data.get("supported_agents") or []
        if isinstance(sup_agents, str):
            sup_agents = [a.strip() for a in sup_agents.split(",") if a.strip()]
        elif not isinstance(sup_agents, list):
            sup_agents = []
        supported_agents = [str(a).lower().strip() for a in sup_agents if str(a).strip()]

        # Permissions
        perms = data.get("permissions") or []
        if isinstance(perms, str):
            perms = [p.strip() for p in perms.split(",") if p.strip()]
        elif not isinstance(perms, list):
            perms = []
        permissions = [str(p).lower().strip() for p in perms if str(p).strip()]

        tags = data.get("tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        elif not isinstance(tags, list):
            tags = []
        tags = [str(t).lower().strip() for t in tags if str(t).strip()]

        triggers = data.get("triggers") or []
        if isinstance(triggers, str):
            triggers = [t.strip() for t in triggers.split(",") if t.strip()]
        elif not isinstance(triggers, list):
            triggers = []
        seen_tags = set(tags)
        for trig in triggers:
            trig_norm = str(trig).lower().strip()
            if trig_norm and trig_norm not in seen_tags:
                tags.append(trig_norm)
                seen_tags.add(trig_norm)

        status = str(data.get("status") or "active").lower().strip()
        if status not in ("active", "experimental", "deprecated"):
            status = "active"

        try:
            priority = int(data.get("priority", 50))
            priority = max(0, min(100, priority))
        except (ValueError, TypeError):
            priority = 50

        conflicts = data.get("conflicts_with") or []
        if isinstance(conflicts, str):
            conflicts = [c.strip() for c in conflicts.split(",") if c.strip()]
        elif not isinstance(conflicts, list):
            conflicts = []
        conflicts = [str(c).lower().strip() for c in conflicts if str(c).strip()]

        requires = data.get("requires") or []
        if isinstance(requires, str):
            requires = [r.strip() for r in requires.split(",") if r.strip()]
        elif not isinstance(requires, list):
            requires = []
        requires = [str(r).lower().strip() for r in requires if str(r).strip()]

        body = text[match.end():]
        trigger_text = extract_trigger_text(body, description)

        return SkillMetadata(
            name=name,
            description=description,
            category=category,
            tags=tags,
            status=status,
            priority=priority,
            conflicts_with=conflicts,
            requires=requires,
            path=resolved_file.parent,
            mtime=stat.st_mtime,
            version=version,
            content_hash=content_hash,
            trust_level=trust_level,
            provenance=provenance,
            supported_agents=supported_agents,
            permissions=permissions,
            trigger_text=trigger_text,
        )
    except SecurityValidationError:
        # Block escaping symlinks or traversal paths
        return None
    except Exception:
        # Fail-open: Never let a corrupted file crash the caller
        return None
