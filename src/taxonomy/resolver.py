"""Ranked skill resolver with pre-compiled token sets, word-boundary tag scoring, and conflict locking."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from collections import defaultdict
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple, Union

from taxonomy.bm25 import BM25Index, STOP_WORDS
from taxonomy.gate import CompoundGate, TECH_2LETTER_TOKENS
from taxonomy.indexer import SkillIndexer
from taxonomy.models import GateResult, ResolutionResult, SkillMetadata, SkillScore
from taxonomy.pragmatics import (
    NATIVE_SLASH_COMMANDS,
    _UNIX_PATH_NAMES,
    classify_speech_act,
    decompose_intent_clauses,
    extract_directive_window,
)
from taxonomy.security import SkillApprovalStore, get_default_approvals_path
from taxonomy.taste import TasteProfile, load_taste_profile
from taxonomy.efficacy import EfficacyTracker
from taxonomy.dag import CyclicDependencyError, SkillDAG
from taxonomy.query_expansion import expand_dev_query

VISUAL_AUTHORITY_CATEGORIES: FrozenSet[str] = frozenset({
    "ui.marketing", "ui.product", "ui.cleanup", "ui.taste", "ui.design",
})

DEFAULT_EXCLUSIVE_CATEGORIES: FrozenSet[str] = frozenset({
    "ui.marketing", "ui.product", "ui.cleanup", "ui.taste", "ui.design",
})

GENERIC_NAME_PARTS = frozenset({
    "design", "review", "frontend", "engineering", "quality", "gate", "code",
    "skill", "skills", "find", "creator", "best", "practices", "pro", "max",
    "ui", "ux", "guide", "development", "director", "independent", "eng",
    "settings", "agent", "tool", "tools", "helper", "util", "utils",
})

NEGATIVE_CLAUSE_REGEX = re.compile(
    r"(?:not for|skip for|skip it for|(?:don't|do not|never) use (?:for|when)|"
    r"for critiquing existing|for auditing a whole)[^.;]*",
    re.IGNORECASE,
)

UI_FRONTEND_SIGNALS = frozenset({
    "ui", "ux", "frontend", "front-end", "react", "nextjs", "next-js", "vue", "svelte",
    "astro", "tailwind", "css", "html", "tsx", "jsx", "landing", "website", "webpage",
    "dashboard", "screen", "screens", "component", "components", "modal", "modals", "dropdown",
    "dropdowns", "popover", "popovers", "toast", "toasts", "button", "buttons", "form", "forms",
    "onboarding", "dialog", "dialogs", "tab", "tabs", "nav", "navbar", "navigation", "menu", "menus",
    "sidebar", "sidebars", "card", "cards", "table", "tables", "avatar", "avatars", "badge", "badges",
    "input", "inputs", "select", "selects", "checkbox", "checkboxes", "slider", "sliders",
    "picker", "pickers", "style", "styles", "styled", "styling", "icon", "icons",
    "canvas", "canvases", "tooltip", "tooltips", "sheet", "sheets", "drawer", "drawers",
    "banner", "banners", "header", "headers", "footer", "footers",
    "carousel", "carousels", "accordion", "accordions", "page", "pages", "view", "views",
    "visual", "visuals", "wireframe", "wireframes", "mockup", "mockups",
    "dom", "svg", "client-side", "gui", "animation", "animations", "animate", "easing",
    "layout", "responsive", "viewport", "accessibility", "wcag", "unslop",
    "slop", "vibecoded", "vibe-coded", "portfolio", "showcase", "hero", "one-pager",
    "widget", "widgets", "palette", "typography", "redesign", "restyle",
    "impeccable", "emil", "sonner", "gsap", "scrollytelling", "figma", "storybook",
    "framer-motion", "fullstack", "full-stack",
})

# Polyglot terms shared between SQL/HTTP/backend schemas and frontend UI (table, header, select, view, etc.)
AMBIGUOUS_POLYGLOT_UI_TERMS = frozenset({
    "table", "tables", "input", "inputs", "select", "selects", "view", "views",
    "header", "headers", "page", "pages", "card", "cards", "drawer", "banner",
    "banners", "sheet", "sheets", "icon", "icons", "avatar", "avatars",
    "badge", "badges", "tab", "tabs", "menu", "menus", "button", "buttons",
    "screen", "screens", "style", "styles", "styled",
})

BACKEND_ONLY_SIGNALS = frozenset({
    "backend", "api", "rest", "graphql", "grpc", "database", "sql", "postgres",
    "postgresql", "mysql", "sqlite", "redis", "kafka", "microservice", "microservices",
    "solidity", "smart-contract", "contract", "foundry", "evm", "defi", "rust", "golang",
    "cli", "daemon", "kernel", "socket", "tcp", "udp", "indexer", "dispatcher",
    "pytest", "fastapi", "django", "flask", "sqlalchemy", "alembic", "docker",
    "kubernetes", "terraform", "ci", "pipeline", "endpoint", "endpoints",
    "webhook", "webhooks", "retries", "backoff", "idempotent", "protobuf", "queue", "worker",
    "jwt", "oauth", "rbac",
})

from taxonomy.registry import (
    get_meta_categories,
    get_opt_in_categories,
    get_opt_in_registry_version,
    get_protected_sentries,
    is_meta_skill,
    is_opt_in_skill,
    is_protected_sentry,
)

UI_CATEGORY_PREFIXES = ("ui.", "frontend.", "quality.animation")

AGY_META_CATEGORIES = get_meta_categories()

AGY_META_SIGNALS = frozenset({
    "antigravity", "agy", "plugin", "plugins", "mcp", "skill", "skills",
    "slash", "keybinding", "keybindings", "sidecar", "sidecars",
    "customization", "customizations", "marketplace", "workflow", "workflows",
    "npx-skills", "skill-creator", "find-skills",
})

PROTECTED_TECH_TERMS: FrozenSet[str] = frozenset({
    "postgres", "postgresql", "redis", "docker", "kubernetes", "k8s",
    "nextjs", "nestjs", "express", "flutter", "server", "serverless",
    "ethers", "hardhat", "foundry", "solidity", "solana", "graphql",
    "tailwind", "fastapi", "django", "flask", "prisma", "pandas", "numpy",
    "ansible", "terraform", "prometheus", "grafana", "nginx", "apache",
    "linux", "windows", "macos", "android", "ios", "rust", "golang",
    "python", "typescript", "javascript", "webpack", "vite", "turborepo",
    "pnpm", "yarn", "npm", "cargo", "css", "aws", "gcp", "azure", "ci", "qa",
    "evm", "zkp", "jwt", "api", "cli", "sdk", "grpc", "rest", "soap",
})

TECH_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "postgres": ("postgresql",),
    "postgresql": ("postgres",),
    "k8s": ("kubernetes",),
    "kubernetes": ("k8s",),
    "next.js": ("nextjs",),
    "nextjs": ("next.js",),
    "vue.js": ("vuejs",),
    "vuejs": ("vue.js",),
    "node.js": ("nodejs",),
    "nodejs": ("node.js",),
    "js": ("javascript",),
    "javascript": ("js",),
    "ts": ("typescript",),
    "typescript": ("ts",),
}

CAMEL_SPLIT_REGEX = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
CODE_TOKEN_REGEX = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
TOKEN_REGEX = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WORD_REGEX = re.compile(r"[a-z0-9]+")


_STEM_PROTECTED_WORDS: FrozenSet[str] = frozenset({
    "string", "spring", "thing", "bring", "ring", "sing", "wing", "king", "swing",
    "failing", "warning", "morning", "evening", "feeling", "meaning", "meeting", "building",
    "setting", "nothing", "something", "anything", "everything", "missing", "existing",
    "document", "argument", "element", "segment", "implement", "payment", "comment",
    "statement", "environment", "deployment", "fragment", "alignment", "experiment",
    "requirement", "management", "assessment", "component", "section", "function",
    "migration", "render", "header", "filter", "order", "layer", "trigger", "browser",
    "cluster", "parser", "framer", "pager", "timer", "tracer", "server", "router",
    "worker", "docker", "handler", "controller", "provider", "adapter", "resolver",
    "indexer", "tracker", "planner", "builder", "checker", "scanner", "debugger",
    "profiler", "compiler", "container", "status", "focus", "class", "pass", "redis",
    "metrics", "analytics", "devops", "basics", "docs", "cors", "saas", "paas", "iaas",
    "this", "his", "yes", "has", "was", "process", "access", "address", "express",
    "ingress", "progress", "harness", "stress", "business", "wireless", "lossless",
})

_STEM_IRREGULARS: Dict[str, str] = {
    "juror": "jury",
    "jurors": "jury",
    "juries": "jury",
    "queries": "query",
    "retries": "retry",
    "libraries": "library",
    "proxies": "proxy",
    "dependencies": "dependency",
    "policies": "policy",
    "entities": "entity",
    "stories": "story",
    "strategies": "strategy",
    "categories": "category",
    "repositories": "repository",
    "fixed": "fix",
    "debugging": "debug",
    "debugged": "debug",
    "testing": "test",
    "tested": "test",
    "logging": "log",
    "logged": "log",
    "shipping": "ship",
    "shipped": "ship",
    "profiling": "profile",
    "profiled": "profile",
    "routing": "route",
    "routed": "route",
    "caching": "cache",
    "cached": "cache",
}


def normalize_stem(word: str) -> str:
    """Domain-preserving deterministic morphological normalizer for technical vocabulary."""
    w = word.lower().strip(".,;:?!'\"()[]{}#*`~")
    if len(w) <= 3 or w in PROTECTED_TECH_TERMS or w in TECH_2LETTER_TOKENS:
        return w
    if w in _STEM_IRREGULARS:
        return _STEM_IRREGULARS[w]
    if w in _STEM_PROTECTED_WORDS:
        return w

    # Plural -ies -> -y
    if w.endswith("ies") and len(w) >= 5:
        return w[:-3] + "y"

    # Plural -es only after sibilants (avoid corrupting silent-e words like frames/pages/times/traces)
    if w.endswith(("ches", "shes", "xes", "zes", "sses")) and len(w) >= 5:
        return w[:-2]

    # Simple plural -s (skip ss/us/is/ous/ics/ops)
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "ous", "ics", "ops")) and len(w) >= 4:
        return w[:-1]

    # Verb -ing / -ed with strict >= 4 char stem guard
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 4:
            stem = w[:-len(suffix)]
            if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
                stem = stem[:-1]
            return stem
    return w


def tokenize_code_aware(text: str) -> Tuple[Set[str], Set[str]]:
    """Tokenize a developer prompt or code text preserving identifiers, frameworks, and symbols.

    Returns:
        (prompt_words, prompt_stems)
    """
    raw_tokens = CODE_TOKEN_REGEX.findall(text)
    prompt_words: Set[str] = set()

    for raw in raw_tokens:
        lower = raw.lower()
        if lower not in STOP_WORDS and len(lower) >= 2:
            prompt_words.add(lower)

        # Dotted frameworks: next.js -> nextjs, next, js
        if "." in lower:
            no_dots = lower.replace(".", "")
            if no_dots not in STOP_WORDS and len(no_dots) >= 2:
                prompt_words.add(no_dots)
            for part in lower.split("."):
                if part and part not in STOP_WORDS and len(part) >= 2:
                    prompt_words.add(part)

        # Snake_case: query_param -> query, param, query_param
        if "_" in lower:
            for part in lower.split("_"):
                if part and part not in STOP_WORDS and len(part) >= 2:
                    prompt_words.add(part)

        # Hyphenated standards: erc-20 -> erc20, erc, 20
        if "-" in lower:
            no_hyphen = lower.replace("-", "")
            if no_hyphen not in STOP_WORDS and len(no_hyphen) >= 2:
                prompt_words.add(no_hyphen)
            for part in lower.split("-"):
                if part and part not in STOP_WORDS and len(part) >= 2:
                    prompt_words.add(part)

        # camelCase splitting: useEffect -> use, effect
        splits = CAMEL_SPLIT_REGEX.split(raw)
        if len(splits) > 1:
            for s in splits:
                s_lower = s.lower()
                if s_lower not in STOP_WORDS and len(s_lower) >= 2:
                    prompt_words.add(s_lower)

    prompt_stems: Set[str] = set()
    for w in prompt_words:
        stem = normalize_stem(w)
        prompt_stems.add(stem)
        # Tech synonyms
        if w in TECH_SYNONYMS:
            for syn in TECH_SYNONYMS[w]:
                prompt_stems.add(normalize_stem(syn))

    return prompt_words, prompt_stems


@dataclass(frozen=True)
class _CompiledSkillTokens:
    mtime: float
    single_tags: Tuple[Tuple[str, str], ...]  # (tag_lower, tag_stem)
    compound_tags: Tuple[Tuple[str, str, Tuple[str, ...]], ...]  # (tag_lower, tag_spaced, part_stems)
    desc_stems: FrozenSet[str]
    name_lower: str
    name_spaced: str
    name_parts: FrozenSet[str]
    is_ui_skill: bool
    is_meta: bool


def _compile_skill_tokens(skill: SkillMetadata) -> _CompiledSkillTokens:
    single_tags: List[Tuple[str, str]] = []
    compound_tags: List[Tuple[str, str, Tuple[str, ...]]] = []

    for tag in skill.tags:
        tag_lower = tag.lower().strip()
        if not tag_lower:
            continue
        if "-" in tag_lower or " " in tag_lower:
            tag_spaced = tag_lower.replace("-", " ")
            parts = tuple(normalize_stem(p) for p in re.split(r"[-\s]+", tag_lower) if p)
            compound_tags.append((tag_lower, tag_spaced, parts))
        else:
            single_tags.append((tag_lower, normalize_stem(tag_lower)))

    cleaned_desc = NEGATIVE_CLAUSE_REGEX.sub(" ", skill.description.lower())
    desc_tokens = WORD_REGEX.findall(cleaned_desc)
    desc_stems = frozenset(
        normalize_stem(w)
        for w in desc_tokens
        if (len(w) >= 3 or w in TECH_2LETTER_TOKENS) and w not in STOP_WORDS
    )

    name_lower = skill.name.lower()
    name_spaced = name_lower.replace("-", " ").replace("_", " ")
    name_parts = frozenset(
        p for p in re.split(r"[-_]+", name_lower)
        if (len(p) >= 3 or p in TECH_2LETTER_TOKENS) and p not in STOP_WORDS and p not in GENERIC_NAME_PARTS
    )
    is_ui_skill = (
        skill.category.startswith(UI_CATEGORY_PREFIXES)
        or any(t.lower() in ("ui", "frontend", "css", "tailwind", "ux") for t in skill.tags)
    )
    is_meta = is_meta_skill(skill)

    return _CompiledSkillTokens(
        mtime=skill.mtime,
        single_tags=tuple(single_tags),
        compound_tags=tuple(compound_tags),
        desc_stems=desc_stems,
        name_lower=name_lower,
        name_spaced=name_spaced,
        name_parts=name_parts,
        is_ui_skill=is_ui_skill,
        is_meta=is_meta,
    )


from taxonomy.lifecycle import (
    LIFECYCLE_PHASE_CATEGORY_MAP,
    PHASE_ALIASES,
    get_categories_for_phase,
    normalize_phase_name,
)

# Canonical phase mapping (ISS-14: enriched with design, planning, understanding, evaluation aliases)
PHASE_CATEGORY_MAP = LIFECYCLE_PHASE_CATEGORY_MAP


_SLASH_TOKEN_RE = re.compile(r"(?:^|[\s\"'`(\[{])/([a-z0-9][a-z0-9_-]{0,63})(?![/.\w-])", re.IGNORECASE)
_SLASH_PACK_PREFIXES = ("gstack-", "pstack-", "mstack-", "astack-", "karpathy-")

DEFAULT_SCORE_DROPOFF_RATIO = 0.48
LARGE_CATALOG_MIN_DOCS = 27
HIGH_CONFIDENCE_MIN_SCORE_LARGE = 18.0
HIGH_CONFIDENCE_REL_MARGIN_LARGE = 0.35
HIGH_CONFIDENCE_REL_MARGIN_SMALL = 0.28
HIGH_CONFIDENCE_ABS_MARGIN_LARGE = 2.0
HIGH_CONFIDENCE_ABS_MARGIN_SMALL = 0.35
SOFT_RESCUE_MIN_HITS = 2
SOFT_RESCUE_MIN_SCORE_LARGE = 10.5
SOFT_RESCUE_MIN_SCORE_SMALL = 8.5
SEMANTIC_RESCUE_MIN_SIMILARITY = 0.58

STRONG_EXPLICIT_UI_SIGNALS = frozenset({
    "ui", "ux", "frontend", "front-end", "react", "nextjs", "next-js", "vue", "svelte",
    "astro", "tailwind", "css", "html", "tsx", "jsx", "landing", "webpage", "website",
    "wcag", "framer-motion", "gsap", "scrollytelling", "storybook", "figma", "browser",
    "unslop", "vibecoded", "vibe-coded",
})


_EXT_CONTEXT_HINTS: Dict[str, str] = {
    ".tsx": "frontend react ui component",
    ".jsx": "frontend react ui component",
    ".css": "frontend css styling tailwind",
    ".scss": "frontend css styling",
    ".vue": "frontend vue ui component",
    ".svelte": "frontend svelte ui component",
    ".html": "frontend html ui",
    ".sol": "solidity smart contract evm",
    ".vy": "solidity smart contract evm",
    ".sql": "postgres sql database indexing",
    ".prisma": "postgres sql database schema",
    ".py": "python backend",
    ".go": "golang go microservices",
    ".rs": "rust systems",
}

_ERROR_CONTEXT_HINTS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("psycopg2", "operationalerror", "deadlock", "pg_", "asyncpg", "sql"), "postgres sql database"),
    (("typeerror", "cannot read properties", "hydration", "rendered more hooks", "useeffect"), "react frontend ui"),
    (("nullpointerexception", "indexoutofboundsexception", "traceback", "keyerror"), "backend debugging"),
    (("reentrancy", "revert", "evm", "solidity", "erc20", "erc721"), "solidity smart contract audit"),
    (("oomkilled", "crashloopbackoff", "ingress", "kubectl", "pod"), "kubernetes k8s container"),
    (("p99", "flamegraph", "memory leak", "high latency"), "performance profiling sre"),
    (("graphql", "apollo", "dataloader"), "graphql apollo schema"),
)


def _extract_context_enrichment(
    touched_files: Optional[Union[str, List[str]]] = None,
    error_text: Optional[str] = None,
    git_diff: Optional[str] = None,
) -> str:
    """Derive deterministic technical routing terms from workspace files, errors, and diffs."""
    tokens: List[str] = []

    if isinstance(touched_files, str):
        all_paths: List[str] = [f.strip() for f in touched_files.split(",") if f.strip()]
    else:
        all_paths = [str(f).strip() for f in (touched_files or []) if str(f).strip()]
    if git_diff:
        for line in git_diff.splitlines():
            if line.startswith(("+++ b/", "--- a/")):
                p = line[6:].strip()
                if p and p != "/dev/null":
                    all_paths.append(p)
        low_diff = git_diff.lower()
        if "pragma solidity" in low_diff:
            tokens.append("solidity smart contract")
        if "select " in low_diff and " from " in low_diff:
            tokens.append("sql postgres database")
        if "@app." in low_diff or "fastapi" in low_diff:
            tokens.append("fastapi python api")
        if "useeffect" in low_diff or "usestate" in low_diff or "classname=" in low_diff:
            tokens.append("react frontend tailwind")

    for raw_path in all_paths:
        p_str = str(raw_path).strip()
        if not p_str:
            continue
        p_obj = Path(p_str)
        low_p = p_str.lower().replace("\\", "/")
        tokens.append(p_obj.name)
        ext = p_obj.suffix.lower()
        if ext in _EXT_CONTEXT_HINTS:
            tokens.append(_EXT_CONTEXT_HINTS[ext])
        if "dockerfile" in low_p or "docker-compose" in low_p:
            tokens.append("docker container devops")
        if "helm" in low_p or "k8s" in low_p or "kubernetes" in low_p or "deployment.y" in low_p:
            tokens.append("kubernetes k8s")
        if ".github/workflows" in low_p:
            tokens.append("ci-cd github-actions pipeline")

    if error_text:
        err_str = str(error_text).strip()
        if err_str:
            tokens.append(err_str[:800])
            low_err = err_str.lower()
            for needles, hint in _ERROR_CONTEXT_HINTS:
                if any(n in low_err for n in needles):
                    tokens.append(hint)

    return " ".join(tokens).strip()


def _is_direct_name_match(
    compiled: _CompiledSkillTokens,
    prompt_words: Set[str],
    lower_prompt: str,
) -> bool:
    base_name = compiled.name_lower.split(":", 1)[-1]
    base_spaced = base_name.replace("-", " ").replace("_", " ")
    is_single_word = ("-" not in base_name and "_" not in base_name)
    if is_single_word:
        if base_name not in lower_prompt:
            return False
        escaped = re.escape(base_name)
        return bool(
            re.search(
                rf"(?<![/\w-])/{escaped}(?![/\w-])"
                rf"|`{escaped}`"
                rf"|\b(?:use|run|invoke|call|load|activate|apply|trigger)\s+(?:the\s+)?{escaped}\b"
                rf"|\b{escaped}\s+skill\b",
                lower_prompt,
            )
        )
    if compiled.name_lower in prompt_words or base_name in prompt_words:
        return True
    if " " in compiled.name_spaced and compiled.name_spaced in lower_prompt and re.search(rf"\b{re.escape(compiled.name_spaced)}\b", lower_prompt):
        return True
    if " " in base_spaced and base_spaced in lower_prompt and re.search(rf"\b{re.escape(base_spaced)}\b", lower_prompt):
        return True
    return False


def _is_explicit_slash_target(skill_name: str, slash_tokens: Set[str]) -> bool:
    """Return True if an explicit /slash token in the prompt targets this skill."""
    if not slash_tokens:
        return False
    base_name = skill_name.lower().split(":", 1)[-1]
    if base_name in slash_tokens:
        return True
    for prefix in _SLASH_PACK_PREFIXES:
        if base_name.startswith(prefix) and base_name[len(prefix):] in slash_tokens:
            return True
    return False


def compute_abstention_threshold(catalog_n: int, base_threshold: float = 3.0) -> float:
    """Compute logarithmic abstention threshold scaled across tiny and large skill catalogs.

    - Small catalogs (N <= 27): scales smoothly from 1.50 (N=1) up to base_threshold (3.00 at N>=8),
      reflecting lower max Robertson-Sparck Jones IDF on tiny corpora.
    - Larger catalogs (N > 27): scales gently as base_threshold + 0.55 * ln(N / 27) so rising
      corpus-wide IDF values (~ln N) cannot erode abstention strictness (~3.72 at N=100,
      ~4.99 at N=1,000, ~5.87 at N=5,000).
    """
    n = max(1, int(catalog_n))
    if n <= LARGE_CATALOG_MIN_DOCS:
        return round(min(base_threshold, max(1.5, 1.0 + math.log(n))), 2)
    return round(base_threshold + 0.55 * math.log(n / float(LARGE_CATALOG_MIN_DOCS)), 2)


def compute_dynamic_budget(total_skills: int) -> int:
    """Judge Guardrail 1: Dynamic 5% Sizing Formula.
    Scales from min 3 on small/medium catalogs up to 5 on large (100+) catalogs.
    Formula: min(5, max(3, math.ceil(0.05 * total_skills)))
    """
    return min(5, max(3, math.ceil(0.05 * max(1, total_skills))))


COMPLEMENTARY_DOMAIN_ROLES: Dict[str, Tuple[str, ...]] = {
    # UI / Marketing / Design -> Engineering + Verification QA + Architecture Lead
    "ui.marketing": ("frontend.engineering", "verification.qa", "frontend.react", "orchestration.lead"),
    "ui.product": ("frontend.engineering", "verification.qa", "frontend.react", "orchestration.lead"),
    "ui.cleanup": ("frontend.engineering", "verification.qa", "frontend.react", "orchestration.lead"),
    "ui.component": ("frontend.engineering", "verification.qa", "frontend.react", "orchestration.lead"),
    "ui.animation": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    "ui.polish": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    "ui.interactive": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    "ui.reference": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    "ui.design": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    # Frontend Engineering / React -> Verification QA + Architecture Lead
    "frontend.engineering": ("verification.qa", "orchestration.lead", "frontend.react"),
    "frontend.react": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    # Backend / Systems / Security -> Architecture Lead + Verification QA + Review
    "backend.api": ("orchestration.lead", "verification.qa", "decision.review"),
    "security.blockchain": ("orchestration.lead", "verification.qa", "decision.review"),
    "ops.performance": ("orchestration.lead", "verification.qa"),
    # Orchestration / Coordination -> Verification QA + Review
    "orchestration.lead": ("verification.qa", "decision.review"),
    "decision.review": ("orchestration.lead", "verification.qa"),
    "quality.animation": ("frontend.engineering", "verification.qa", "orchestration.lead"),
    # Antigravity tooling
    "antigravity.config": ("antigravity.docs", "verification.qa", "orchestration.lead"),
    "antigravity.docs": ("antigravity.config", "verification.qa", "orchestration.lead"),
    "ecosystem.plugin": ("antigravity.config", "verification.qa", "orchestration.lead"),
    "agy.skills": ("antigravity.config", "verification.qa", "orchestration.lead"),
    "automation.cron": ("orchestration.lead", "verification.qa"),
}


_AUTO_SEMANTIC_PROVIDER = object()


class SkillResolver:
    """Evaluates prompts through the gate and resolves ranked skills from the index."""

    def __init__(
        self,
        indexer: SkillIndexer,
        max_skills: Optional[int] = None,
        taste_profile: Optional[TasteProfile] = None,
        workspace_root: Optional[Path | str] = None,
        efficacy_tracker: Optional[EfficacyTracker] = None,
        enable_efficacy_bias: bool = True,
        enable_triad: bool = True,
        exclusive_categories: Optional[Set[str]] = None,
        score_dropoff_ratio: float = DEFAULT_SCORE_DROPOFF_RATIO,
        allow_sentry_override: bool = False,
        route_tier_1: bool = False,
        fingerprint: Optional[Any] = None,
        approval_store: Optional[SkillApprovalStore] = None,
        require_skill_approval: Optional[bool] = None,
        semantic_provider: Any = _AUTO_SEMANTIC_PROVIDER,
    ):
        self.indexer = indexer
        if semantic_provider is _AUTO_SEMANTIC_PROVIDER:
            self._explicit_semantic_provider = False
            env_backend = os.getenv("TAXONOMY_SEMANTIC_BACKEND", "").strip().lower()
            if env_backend and env_backend not in ("none", "off", "false", "0", "disabled", "brain"):
                from taxonomy.semantic_gate import create_local_semantic_provider
                self.semantic_provider = create_local_semantic_provider()
            else:
                from taxonomy.semantic_brain import create_local_semantic_brain
                self.semantic_provider = create_local_semantic_brain()
        else:
            self._explicit_semantic_provider = semantic_provider is not None
            self.semantic_provider = semantic_provider
        gate_semantic_provider = (
            self.semantic_provider
            if (
                self.semantic_provider is not None
                and not hasattr(self.semantic_provider, "score_texts")
                and hasattr(self.semantic_provider, "compute_similarity")
            )
            else None
        )
        self.gate = CompoundGate(route_tier_1=route_tier_1, semantic_provider=gate_semantic_provider)
        self.enable_triad = enable_triad
        self.skill_dag = SkillDAG(self.indexer)
        self.exclusive_categories = set(exclusive_categories) if exclusive_categories is not None else set(DEFAULT_EXCLUSIVE_CATEGORIES)
        self.score_dropoff_ratio = score_dropoff_ratio
        self.allow_sentry_override = allow_sentry_override
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else None
        if fingerprint is not None:
            self.fingerprint = fingerprint
        elif self.workspace_root:
            try:
                from taxonomy.fingerprint import detect_project_fingerprint
                self.fingerprint = detect_project_fingerprint(self.workspace_root)
            except Exception:
                self.fingerprint = None
        else:
            self.fingerprint = None
        if max_skills is not None:
            self.max_skills = max_skills
        else:
            active_count = len([s for s in self.indexer.all_skills if s.status != "deprecated"])
            self.max_skills = compute_dynamic_budget(active_count)

        if taste_profile is not None:
            self.taste_profile = taste_profile
        else:
            self.taste_profile = load_taste_profile(workspace_root=workspace_root)

        self._is_fullstack_from_taste = False
        if self.taste_profile and not self.taste_profile.is_empty():
            has_fe_pref = any(k.startswith(("frontend.", "ui.")) for k in self.taste_profile.preferred_skills)
            has_be_pref = any(
                k.startswith(("backend.", "db.", "api.", "security.blockchain", "systems."))
                for k in self.taste_profile.preferred_skills
            )
            self._is_fullstack_from_taste = has_fe_pref and has_be_pref

        self.enable_efficacy_bias = enable_efficacy_bias
        if efficacy_tracker is not None:
            self.efficacy_tracker = efficacy_tracker
        else:
            try:
                self.efficacy_tracker = EfficacyTracker(workspace_root=self.workspace_root)
            except Exception:
                self.efficacy_tracker = None

        if require_skill_approval is None:
            env_req = os.getenv("TAXONOMY_REQUIRE_APPROVAL", "").strip().lower()
            self.require_skill_approval = env_req in ("1", "true", "yes")
        else:
            self.require_skill_approval = bool(require_skill_approval)

        if approval_store is not None:
            self.approval_store: Optional[SkillApprovalStore] = approval_store
        else:
            default_approvals = get_default_approvals_path()
            self.approval_store = (
                SkillApprovalStore(default_approvals)
                if (self.require_skill_approval or default_approvals.is_file())
                else None
            )

        self.bm25_index = BM25Index()
        self.bm25_index.build(self.indexer.all_skills, catalog_hash=self.get_catalog_hash())

        self._neural_triage: Optional[Any] = None
        self._meta_scorer: Optional[Any] = None
        if self.semantic_provider is not None and getattr(self.semantic_provider, "supports_hybrid", False):
            try:
                from taxonomy.meta_scorer import CalibratedMetaScorer
                self._meta_scorer = CalibratedMetaScorer()
            except Exception:
                self._meta_scorer = None

        self._compiled_cache: Dict[str, _CompiledSkillTokens] = {}
        self._opt_in_cache: Dict[Tuple[str, float], bool] = {}
        self._opt_in_cache_version: int = -1
        # Pre-compile tokens for all indexed skills so query #1 has zero cold-compilation latency
        for skill in self.indexer.all_skills:
            self._get_compiled(skill)

    def _get_compiled(self, skill: SkillMetadata) -> _CompiledSkillTokens:
        cached = self._compiled_cache.get(skill.name)
        if cached is None or cached.mtime != skill.mtime:
            cached = _compile_skill_tokens(skill)
            self._compiled_cache[skill.name] = cached
        return cached

    def _is_skill_trust_blocked(self, skill: SkillMetadata, refresh: bool = False) -> bool:
        """Fail closed if a pinned skill was tampered with or unapproved when approval is required."""
        if self.approval_store is None:
            return bool(self.require_skill_approval and skill.trust_level in ("workspace", "community"))
        st = self.approval_store.status(skill, refresh=refresh)
        if st == "modified":
            return True
        if self.require_skill_approval and skill.trust_level in ("workspace", "community"):
            return st != "approved"
        return False

    def _is_repo_incompatible(
        self,
        skill: SkillMetadata,
        active_fp: Optional[Any],
        direct_name_match: bool,
        direct_prefer: Set[str],
        prompt_words: Optional[Set[str]] = None,
        lower_prompt: str = "",
    ) -> bool:
        """Suppress environment-impossible skills (including when workspace is None unless explicitly asked)."""
        if direct_name_match or skill.name in direct_prefer:
            return False
        pw = prompt_words or set()
        name_low = skill.name.lower()

        # iOS / Swift platform skills
        if skill.category == "mobile.ios" or name_low.startswith("gstack-ios-"):
            if active_fp is not None:
                if not getattr(active_fp, "has_ios", False):
                    return True
            else:
                ios_signals = {"ios", "swift", "swiftui", "uikit", "xcode", "iphone", "ipad", "cocoapods"}
                if not pw.intersection(ios_signals):
                    return True

        # GitHub Actions CI audit
        if name_low == "gstack-ci-audit":
            if active_fp is not None:
                if not getattr(active_fp, "has_github_workflows", False):
                    return True
            else:
                if "github actions" not in lower_prompt and "ci-audit" not in pw and not ({"workflow", "workflows", "github"} & pw and "ci" in pw):
                    return True

        # gbrain knowledge base utilities
        if "gbrain" in name_low:
            if active_fp is not None:
                if not getattr(active_fp, "has_gbrain", False) and "gbrain" not in pw:
                    return True
            elif "gbrain" not in pw:
                return True

        # Blockchain / Solidity security skills on confirmed non-contract repos
        if skill.category == "security.blockchain" or skill.category.startswith("web3.") or "solidity" in name_low:
            web3_signals = {
                "solidity", "evm", "foundry", "hardhat", "smart-contract",
                "erc20", "erc721", "defi", "flashloan", "reentrancy",
                "blockchain", "web3", "vyper", "wagmi", "viem", "seaport",
            }
            if active_fp is not None and not getattr(active_fp, "has_contracts", False):
                if not pw.intersection(web3_signals):
                    return True

        # React / Next.js specialist skills on confirmed non-JS/non-frontend repos
        if ("react" in name_low or "nextjs" in name_low) and active_fp is not None:
            ecosystems = {e.lower() for e in getattr(active_fp, "detected_ecosystems", [])}
            has_js_or_fe = bool(
                getattr(active_fp, "has_frontend", False)
                or ecosystems.intersection({"nodejs", "javascript", "typescript", "react", "nextjs", "vue", "svelte", "astro"})
            )
            if not has_js_or_fe and not pw.intersection({"react", "nextjs", "jsx", "tsx", "frontend"}):
                return True

        return False

    def _is_opt_in_allowed(
        self,
        skill: SkillMetadata,
        prompt_words: Set[str],
        lower_prompt: str,
        slash_tokens: Set[str],
        direct_name_match: bool,
        direct_prefer: Set[str],
    ) -> bool:
        """Restrict hyper-niche utilities and micro-principles unless explicitly invoked."""
        cur_ver = get_opt_in_registry_version()
        if self._opt_in_cache_version != cur_ver:
            self._opt_in_cache.clear()
            self._opt_in_cache_version = cur_ver
        opt_key = (skill.name, skill.mtime)
        is_opt = self._opt_in_cache.get(opt_key)
        if is_opt is None:
            is_opt = is_opt_in_skill(skill)
            self._opt_in_cache[opt_key] = is_opt
        if not is_opt:
            return True
        if skill.name in direct_prefer or direct_name_match or _is_explicit_slash_target(skill.name, slash_tokens):
            return True
        base_name = skill.name.lower().split(":", 1)[-1]
        spaced = base_name.replace("-", " ").replace("_", " ")
        if ("-" in base_name or "_" in base_name) and (
            base_name in prompt_words
            or (spaced in lower_prompt and re.search(rf"\b{re.escape(spaced)}\b", lower_prompt))
        ):
            return True
        if base_name.startswith("gstack-"):
            short_name = base_name[len("gstack-"):]
            if "-" in short_name and short_name in prompt_words:
                return True
            if short_name == "setup-browser-cookies" and re.search(r"\bsetup browser cookies\b", lower_prompt):
                return True
        if base_name in ("create-verification-skill", "create-formal-verification-skill", "maintain-verification-skill", "maintain-formal-verification-skill"):
            if re.search(r"\b(?:formal\s+)?verification\s+skill\b", lower_prompt):
                return True
        if base_name.startswith("principle-") or skill.category.lower().strip() in get_opt_in_categories():
            if re.search(r"\b(?:pstack|poteto)\s+principles?\b", lower_prompt):
                return True
        return False

    @staticmethod
    def _is_suppressed_by_negation(
        skill: SkillMetadata,
        suppressed_intents: FrozenSet[str],
        direct_prefer: Set[str],
        slash_tokens: Set[str],
    ) -> bool:
        """Block skills matching an explicitly negated action in the prompt (e.g. 'don't write tests')."""
        if not suppressed_intents:
            return False
        if skill.name in direct_prefer or _is_explicit_slash_target(skill.name, slash_tokens):
            return False
        base = skill.name.lower().split(":", 1)[-1]
        cat = skill.category.lower()
        tags = {t.lower() for t in skill.tags}

        if "testing" in suppressed_intents:
            if cat == "verification.qa" or base in {
                "tdd", "pstack-tdd", "test-driven-development",
                "gstack-qa", "gstack-qa-only", "gstack-browse", "gstack-test-audit",
                "engineering-quality-gate", "verification-before-completion",
            }:
                return True
        if "review" in suppressed_intents or "code_review" in suppressed_intents:
            if cat == "decision.review" or base in {
                "code-review", "gstack-review", "pstack-review",
                "requesting-code-review", "receiving-code-review",
                "independent-jury", "adversarial-review",
            }:
                return True
        if "implement" in suppressed_intents or "implementation" in suppressed_intents:
            if base in {"implement", "executing-plans", "subagent-driven-development"}:
                return True
        if "deploy" in suppressed_intents or "commit_push" in suppressed_intents:
            if base in {"gstack-ship", "gstack-land-and-deploy", "pr"} or "ship" in tags:
                return True
        if "ui" in suppressed_intents or "design_ui" in suppressed_intents:
            if cat.startswith(UI_CATEGORY_PREFIXES):
                return True
        return False

    def _is_candidate_blocked(
        self,
        skill: SkillMetadata,
        compiled: _CompiledSkillTokens,
        active_fp: Optional[Any],
        suppress_ui_categories: bool,
        has_agy_meta_signal: bool,
        prompt_words: Set[str],
        lower_prompt: str,
        slash_tokens: Set[str],
        direct_name_match: bool,
        direct_prefer: Set[str],
        suppressed_intents: FrozenSet[str] = frozenset(),
    ) -> bool:
        """Shared eligibility filter across scoring, triad pairing, and backfill passes."""
        if self._is_suppressed_by_negation(skill, suppressed_intents, direct_prefer, slash_tokens):
            return True
        if self._is_repo_incompatible(skill, active_fp, direct_name_match, direct_prefer, prompt_words, lower_prompt):
            return True
        if not self._is_opt_in_allowed(skill, prompt_words, lower_prompt, slash_tokens, direct_name_match, direct_prefer):
            return True
        if suppress_ui_categories and not direct_name_match and compiled.is_ui_skill:
            return True
        if compiled.is_meta and not has_agy_meta_signal and not direct_name_match:
            return True
        return False

    def _get_neural_triage(self) -> Optional[Any]:
        if self._neural_triage is not None:
            return self._neural_triage
        try:
            from taxonomy.neural_triage import NeuralTriageEngine
            eng = NeuralTriageEngine()
            self._neural_triage = eng if eng.is_ready() else False
        except Exception:
            self._neural_triage = False
        return self._neural_triage if self._neural_triage is not False else None

    def _build_gate_bypass_result(
        self,
        gate_res: GateResult,
        start_time: float,
        catalog_hash: Optional[str] = None,
        phase: Optional[str] = None,
        direct_prefer: Optional[Set[str]] = None,
        enable_triad: bool = True,
        allow_sentry_override: bool = False,
        shadow_mode: bool = False,
        speech_act: Optional[str] = None,
        p_coding: Optional[float] = None,
        decomposed_clauses: Optional[List[str]] = None,
    ) -> ResolutionResult:
        """Construct a clean zero-skill abstention result when the gate vetoes routing."""
        total_elapsed = (time.perf_counter() - start_time) * 1000
        resolved_catalog_hash = catalog_hash if catalog_hash is not None else self.get_catalog_hash()
        config_hash = self.compute_config_hash(
            phase=phase,
            direct_prefer=direct_prefer,
            enable_triad=enable_triad,
            allow_sentry_override=allow_sentry_override,
        )
        return ResolutionResult(
            gate=gate_res,
            selected_skills=[],
            category_scores={},
            total_latency_ms=total_elapsed,
            taste_profile_source=None,
            skill_scores={},
            confidence="none",
            confidence_score=0.0,
            margin=0.0,
            relative_margin=0.0,
            dispatch_mode="abstain",
            abstained=True,
            abstention_reason=f"gate_bypassed ({gate_res.reason})",
            catalog_hash=resolved_catalog_hash,
            config_hash=config_hash,
            shadow_mode=shadow_mode,
            shadow_skills=[],
            primary_skill=None,
            speech_act=speech_act,
            p_coding=p_coding,
            decomposed_clauses=list(decomposed_clauses or []),
        )

    def _run_skill_semantic_rescue(
        self,
        effective_prompt: str,
        all_skills: List[SkillMetadata],
        catalog_hash: str,
        phase_categories: Optional[Set[str]],
        active_fp: Optional[Any],
        suppress_ui_categories: bool,
        has_agy_meta_signal: bool,
        prompt_words: Set[str],
        lower_prompt: str,
        slash_tokens: Set[str],
        direct_prefer: Set[str],
        effective_allow_sentry_override: bool,
        effective_threshold: float,
        direct_min_score: float,
    ) -> List[Tuple[str, float, float]]:
        """Run optional lazy skill-level semantic similarity rescue over eligible skills."""
        if self.semantic_provider is None or not hasattr(self.semantic_provider, "score_texts"):
            return []

        sem_texts: Dict[str, str] = {}
        for skill in all_skills:
            if skill.status == "deprecated" or self._is_skill_trust_blocked(skill):
                continue
            if phase_categories and skill.category not in phase_categories:
                continue
            is_sentry = is_protected_sentry(skill, allow_override=effective_allow_sentry_override) or (
                not effective_allow_sentry_override and skill.category in ("decision.review", "verification.qa")
            )
            if (
                self.taste_profile
                and not self.taste_profile.is_empty()
                and skill.name in self.taste_profile.avoid_skills
                and skill.name not in direct_prefer
                and not is_sentry
            ):
                continue
            compiled = self._get_compiled(skill)
            direct_name_match = _is_direct_name_match(compiled, prompt_words, lower_prompt)
            if self._is_candidate_blocked(
                skill,
                compiled,
                active_fp,
                suppress_ui_categories,
                has_agy_meta_signal,
                prompt_words,
                lower_prompt,
                slash_tokens,
                direct_name_match,
                direct_prefer,
            ):
                continue
            trig = getattr(skill, "trigger_text", "")[:200]
            tag_str = " ".join(skill.tags[:10])
            sem_texts[skill.name] = f"{skill.name.replace('-', ' ')}: {skill.description} {tag_str} {trig}".strip()

        if not sem_texts:
            return []

        try:
            sim_scores = self.semantic_provider.score_texts(
                effective_prompt,
                sem_texts,
                catalog_hash=catalog_hash,
            )
        except Exception:
            return []

        if not isinstance(sim_scores, dict) or not sim_scores:
            return []

        ranked = sorted(
            (
                (name, float(sim))
                for name, sim in sim_scores.items()
                if name in sem_texts and float(sim) >= SEMANTIC_RESCUE_MIN_SIMILARITY
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )[:5]
        if not ranked:
            return []

        # Map cosine similarity [SEMANTIC_RESCUE_MIN_SIMILARITY..1.0] into shortlist-only score range
        cap_low = effective_threshold + 0.2
        cap_high = max(cap_low + 0.1, min(effective_threshold + 4.0, direct_min_score - 0.25))
        denom = max(1e-6, 1.0 - SEMANTIC_RESCUE_MIN_SIMILARITY)
        rescued: List[Tuple[str, float, float]] = []
        for name, sim in ranked:
            ratio = max(0.0, min(1.0, (sim - SEMANTIC_RESCUE_MIN_SIMILARITY) / denom))
            syn_score = round(cap_low + ratio * (cap_high - cap_low), 2)
            rescued.append((name, syn_score, sim))
        return rescued

    def _is_repo_local_taste_blocked(self, skill: SkillMetadata, direct_prefer: Set[str], refresh: bool = False) -> bool:
        """Prevent cloned repo .taxonomy/taste.json from boosting unapproved repo-local skills."""
        if skill.name in direct_prefer:
            return False
        if not self.taste_profile or self.taste_profile.source not in ("workspace", "workspace+user"):
            return False
        is_repo_local = skill.trust_level == "workspace"
        if not is_repo_local and self.workspace_root and skill.path:
            try:
                Path(skill.path).resolve(strict=False).relative_to(self.workspace_root)
                is_repo_local = True
            except ValueError:
                pass
        if not is_repo_local:
            return False
        return not bool(self.approval_store and self.approval_store.is_approved(skill, refresh=refresh))

    def _get_guarded_taste_bias(
        self,
        skill: SkillMetadata,
        direct_prefer: Set[str],
        allow_sentry_override: bool,
    ) -> float:
        """Return taste bias clamped against unapproved repo-local self-promotion."""
        if not self.taste_profile:
            return 0.0
        bias = self.taste_profile.get_bias(
            skill,
            direct_prefer=direct_prefer,
            allow_sentry_override=allow_sentry_override,
        )
        if bias > 0.0 and self._is_repo_local_taste_blocked(skill, direct_prefer):
            return 0.0
        return bias

    def _compute_efficacy_bias(self, skill_name: str) -> float:
        """Compute empirical outcome efficacy bias [-1.5, +1.5] if tracker is active (ISS-15/16)."""
        if not (self.enable_efficacy_bias and self.efficacy_tracker):
            return 0.0
        if hasattr(self.efficacy_tracker, "compute_efficacy_bias"):
            try:
                return self.efficacy_tracker.compute_efficacy_bias(skill_name, max_bias=1.5, refresh=False)
            except TypeError:
                return self.efficacy_tracker.compute_efficacy_bias(skill_name, max_bias=1.5)
        eff_stat = self.efficacy_tracker.get_skill_stats(skill_name)
        if eff_stat and (eff_stat.total_evaluations + eff_stat.tests_passed + eff_stat.tests_failed) >= 2:
            raw_bias = (eff_stat.win_rate - 50.0) / 100.0
            return round(max(-1.5, min(1.5, raw_bias)), 2)
        return 0.0

    def get_catalog_hash(self) -> str:
        """Return the deterministic 16-hex digest of the active indexed catalog."""
        if hasattr(self.indexer, "compute_catalog_hash"):
            return self.indexer.compute_catalog_hash()
        skills_summary = []
        for s in sorted(self.indexer.all_skills, key=lambda x: x.name):
            if s.status == "deprecated":
                continue
            skills_summary.append({
                "name": s.name,
                "category": s.category,
                "tags": sorted(s.tags),
                "priority": s.priority,
                "requires": sorted(s.requires),
                "conflicts_with": sorted(s.conflicts_with),
                "mtime": round(s.mtime, 2),
                "version": getattr(s, "version", "1.0.0"),
                "content_hash": getattr(s, "content_hash", ""),
            })
        if not skills_summary:
            return "empty_catalog000"
        raw = json.dumps(skills_summary, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def compute_config_hash(
        self,
        phase: Optional[str] = None,
        direct_prefer: Optional[Set[str]] = None,
        enable_triad: Optional[bool] = None,
        allow_sentry_override: Optional[bool] = None,
    ) -> str:
        """Return a deterministic 16-hex digest of active resolver configuration."""
        taste_h = self.taste_profile.compute_hash() if self.taste_profile else "empty_taste_0000"
        if self.semantic_provider is None:
            sem_sig = "none"
        else:
            sem_backend = getattr(self.semantic_provider, "backend", None)
            sem_model = getattr(self.semantic_provider, "model", None)
            sem_sig = (
                f"{type(self.semantic_provider).__name__}:{sem_backend or ''}:{sem_model or ''}"
            )
        cfg_dict = {
            "taste_hash": taste_h,
            "max_skills": self.max_skills,
            "enable_triad": self.enable_triad if enable_triad is None else bool(enable_triad),
            "exclusive_categories": sorted(list(self.exclusive_categories)),
            "score_dropoff_ratio": round(self.score_dropoff_ratio, 4),
            "allow_sentry_override": (
                self.allow_sentry_override if allow_sentry_override is None else bool(allow_sentry_override)
            ),
            "enable_efficacy_bias": self.enable_efficacy_bias,
            "protected_sentries": sorted(list(get_protected_sentries())),
            "phase": normalize_phase_name(phase) or "",
            "direct_prefer": sorted(list(direct_prefer or [])),
            "semantic_provider": sem_sig,
        }
        raw = json.dumps(cfg_dict, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def resolve(
        self,
        prompt: str,
        force_route: bool = False,
        phase: Optional[str] = None,
        prefer: Optional[Union[str, List[str], Set[str]]] = None,
        record_attribution: bool = False,
        min_confidence_threshold: float = 3.0,
        allow_low_confidence: bool = False,
        enable_triad: Optional[bool] = None,
        allow_sentry_override: Optional[bool] = None,
        fingerprint: Optional[Any] = None,
        shadow_mode: bool = False,
        touched_files: Optional[List[str]] = None,
        error_text: Optional[str] = None,
        git_diff: Optional[str] = None,
        record_telemetry: bool = True,
    ) -> ResolutionResult:
        """Resolve a prompt to a ranked subset of specialized skills using optional workspace context and taste profiles."""
        start_time = time.perf_counter()
        effective_enable_triad = self.enable_triad if enable_triad is None else bool(enable_triad)
        effective_allow_sentry_override = (
            self.allow_sentry_override if allow_sentry_override is None else bool(allow_sentry_override)
        )

        # Normalize prefer overrides
        direct_prefer: Set[str] = set()
        if prefer:
            if isinstance(prefer, str):
                direct_prefer.add(prefer.strip())
            elif isinstance(prefer, (list, tuple, set)):
                direct_prefer.update(str(p).strip() for p in prefer if str(p).strip())

        context_enrichment = _extract_context_enrichment(
            touched_files=touched_files,
            error_text=error_text,
            git_diff=git_diff,
        )
        raw_prompt_lower = prompt.lower()
        slash_tokens = {
            m.group(1).lower()
            for m in _SLASH_TOKEN_RE.finditer(raw_prompt_lower)
            if m.group(1).lower() not in NATIVE_SLASH_COMMANDS
            and m.group(1).lower() not in _UNIX_PATH_NAMES
        }
        has_real_slash_override = bool(
            slash_tokens
            and any(_is_explicit_slash_target(s.name, slash_tokens) for s in self.indexer.all_skills)
        )

        prag = classify_speech_act(prompt)
        suppressed_intents = prag.negation.suppressed_intents
        if (
            prag.should_veto
            and not force_route
            and not direct_prefer
            and not has_real_slash_override
        ):
            gate_res = GateResult(
                should_route=False,
                tier=prag.tier,
                reason=prag.reason or prag.act,
                latency_ms=round((time.perf_counter() - start_time) * 1000, 3),
            )
            if record_telemetry:
                from taxonomy.telemetry import telemetry
                telemetry.record_gate(gate_res.tier, gate_res.should_route, gate_res.latency_ms, gate_res.reason)
            return self._build_gate_bypass_result(
                gate_res=gate_res,
                start_time=start_time,
                phase=phase,
                direct_prefer=direct_prefer,
                enable_triad=effective_enable_triad,
                allow_sentry_override=effective_allow_sentry_override,
                shadow_mode=shadow_mode,
            )

        directive_base = prag.negation.positive_text or prag.directive.directive_text
        if prag.directive.pasted_signals:
            directive_base = f"{directive_base} {prag.directive.pasted_signals}".strip()
        routing_body = directive_base if directive_base else extract_directive_window(prompt).directive_text
        effective_prompt = f"{routing_body} {context_enrichment}".strip() if context_enrichment else routing_body

        # Step 1: Gate evaluation (delay telemetry until any soft BM25F/semantic rescue completes)
        t_before_gate = time.perf_counter()
        gate_res = self.gate.evaluate(effective_prompt, record_telemetry=False)
        gate_io_overhead = max(0.0, (time.perf_counter() - t_before_gate) - (gate_res.latency_ms / 1000.0))
        start_time += gate_io_overhead

        soft_rescue_candidate = (
            not gate_res.should_route
            and not force_route
            and gate_res.reason == "default_unmatched"
        )

        # Explicit casual, metaphor, explanation, and micro-fix vetoes return immediately (0 BM25 work)
        if not gate_res.should_route and not force_route and not soft_rescue_candidate:
            if record_telemetry:
                from taxonomy.telemetry import telemetry
                telemetry.record_gate(gate_res.tier, gate_res.should_route, gate_res.latency_ms, gate_res.reason)
            return self._build_gate_bypass_result(
                gate_res=gate_res,
                start_time=start_time,
                phase=phase,
                direct_prefer=direct_prefer,
                enable_triad=effective_enable_triad,
                allow_sentry_override=effective_allow_sentry_override,
                shadow_mode=shadow_mode,
            )

        # Step 2: Code-aware tokenization preserving technical identifiers, frameworks, and context
        lower_prompt = effective_prompt.lower()
        prompt_words, prompt_stems = tokenize_code_aware(effective_prompt)
        expanded_words, expanded_stems = expand_dev_query(
            lower_prompt, prompt_words, prompt_stems, stemmer=normalize_stem
        )

        # Domain Negative Selection: if prompt has pure backend/systems signals and zero UI/frontend signals,
        # or if active repo fingerprint is strictly pure-backend without explicit UI technology terms,
        # lock out UI/frontend categories unless the user explicitly names a UI skill.
        has_prose_writing_signal = bool(
            prompt_words.intersection({"prose", "writing", "essay", "essays", "blog", "article", "articles", "copywriting"})
        )
        non_slop_ui_signals = UI_FRONTEND_SIGNALS - {"slop"}
        has_ui_signal = bool(prompt_words.intersection(non_slop_ui_signals if has_prose_writing_signal else UI_FRONTEND_SIGNALS))
        has_strong_ui_signal = bool(prompt_words.intersection(STRONG_EXPLICIT_UI_SIGNALS))
        has_non_polyglot_ui_signal = bool(prompt_words.intersection((non_slop_ui_signals if has_prose_writing_signal else UI_FRONTEND_SIGNALS) - AMBIGUOUS_POLYGLOT_UI_TERMS))
        has_backend_signal = bool(prompt_words.intersection(BACKEND_ONLY_SIGNALS))

        # Check full-stack context from active fingerprint or precomputed taste preferences
        active_fp = fingerprint if fingerprint is not None else self.fingerprint
        is_fullstack_project = (
            getattr(active_fp, "is_fullstack", False)
            if active_fp is not None
            else self._is_fullstack_from_taste
        )
        is_pure_backend_repo = bool(active_fp is not None and getattr(active_fp, "is_pure_backend", False))

        if (is_pure_backend_repo or has_prose_writing_signal) and not has_strong_ui_signal and not has_non_polyglot_ui_signal:
            suppress_ui_categories = True
            soft_suppress_ui = False
        elif is_pure_backend_repo and not has_strong_ui_signal:
            suppress_ui_categories = True
            soft_suppress_ui = False
        elif has_backend_signal and not has_strong_ui_signal and not has_non_polyglot_ui_signal:
            if is_fullstack_project:
                suppress_ui_categories = False
                soft_suppress_ui = True
            else:
                suppress_ui_categories = True
                soft_suppress_ui = False
        elif has_ui_signal:
            suppress_ui_categories = False
            soft_suppress_ui = False
        elif has_backend_signal:
            if is_fullstack_project:
                suppress_ui_categories = False
                soft_suppress_ui = True
            else:
                suppress_ui_categories = True
                soft_suppress_ui = False
        else:
            suppress_ui_categories = False
            soft_suppress_ui = False

        has_agy_meta_signal = bool(prompt_words.intersection(AGY_META_SIGNALS))

        scores: Dict[str, float] = {}
        lexical_base_scores: Dict[str, float] = {}
        lexical_hits_by_skill: Dict[str, int] = {}
        skill_score_details: Dict[str, SkillScore] = {}
        category_scores: Dict[str, float] = defaultdict(float)
        taste_applied = False
        active_taste_source: Optional[str] = None

        # Determine phase allowed categories (ISS-14: supporting canonical aliases like 'design', 'planning', 'qa')
        phase_categories: Optional[Set[str]] = None
        if phase:
            phase_categories = get_categories_for_phase(phase)

        all_skills = self.indexer.all_skills
        catalog_hash = self.get_catalog_hash()

        # Ensure BM25 inverted index is synchronized with catalog
        self.bm25_index.build(all_skills, catalog_hash=catalog_hash)
        bm25_scores, bm25_hits = self.bm25_index.score_query(
            prompt_words,
            prompt_stems,
            lower_prompt,
            expanded_words=expanded_words,
            expanded_stems=expanded_stems,
        )

        # Track whether any candidate in UI or backend domains matched lexically before synthetic taste fallbacks
        any_ui_lexical_hit = False
        any_backend_lexical_hit = False
        for s_name, hits in bm25_hits.items():
            if hits > 0 and bm25_scores.get(s_name, 0.0) > 0.0:
                sk = self.indexer.get_skill(s_name)
                if sk is not None:
                    if self._get_compiled(sk).is_ui_skill:
                        any_ui_lexical_hit = True
                    if sk.category.startswith(("backend.", "db.", "api.")):
                        any_backend_lexical_hit = True
                if any_ui_lexical_hit and any_backend_lexical_hit:
                    break

        taste_is_empty = (self.taste_profile is None) or self.taste_profile.is_empty()
        taste_named_skills: Set[str] = set(direct_prefer)
        if self.taste_profile and not taste_is_empty:
            taste_named_skills.update(self.taste_profile.weights.keys())
            taste_named_skills.update(self.taste_profile.avoid_skills)
            taste_named_skills.update(self.taste_profile.preferred_skills.values())

        if self.approval_store is not None:
            self.approval_store._refresh_if_changed()
        if self.enable_efficacy_bias and self.efficacy_tracker and hasattr(self.efficacy_tracker, "refresh_if_modified"):
            self.efficacy_tracker.refresh_if_modified()
        efficacy_skills_dict = (
            getattr(self.efficacy_tracker, "_skills", None)
            if (self.enable_efficacy_bias and self.efficacy_tracker)
            else None
        )
        efficacy_named_skills: Set[str] = set(efficacy_skills_dict.keys()) if efficacy_skills_dict else set()

        # Pre-truncation eligibility filtering (Issue 12): filter blocked/opt-in/repo-incompatible/negated skills
        # BEFORE heapq.nlargest(64) truncation so incompatible skills cannot evict real lower-scored candidates.
        _elig_cache: Dict[str, bool] = {}

        def _skill_is_eligible(skill: SkillMetadata) -> bool:
            cached_elig = _elig_cache.get(skill.name)
            if cached_elig is not None:
                return cached_elig
            if skill.status == "deprecated" or self._is_skill_trust_blocked(skill):
                _elig_cache[skill.name] = False
                return False
            if phase_categories and skill.category not in phase_categories:
                _elig_cache[skill.name] = False
                return False
            compiled = self._get_compiled(skill)
            direct_name_match = _is_direct_name_match(compiled, prompt_words, lower_prompt)
            elig = not self._is_candidate_blocked(
                skill,
                compiled,
                active_fp,
                suppress_ui_categories,
                has_agy_meta_signal,
                prompt_words,
                lower_prompt,
                slash_tokens,
                direct_name_match,
                direct_prefer,
                suppressed_intents=suppressed_intents,
            )
            _elig_cache[skill.name] = elig
            return elig

        raw_pool_names = set(bm25_hits.keys()) | taste_named_skills | (efficacy_named_skills & set(bm25_hits.keys()))
        if slash_tokens:
            for sk in all_skills:
                if _is_explicit_slash_target(sk.name, slash_tokens):
                    raw_pool_names.add(sk.name)

        eligible_pool: List[SkillMetadata] = []
        for name in raw_pool_names:
            sk = self.indexer.get_skill(name)
            if sk is not None and _skill_is_eligible(sk):
                eligible_pool.append(sk)

        if len(eligible_pool) > 64:
            import heapq
            top_eligible = heapq.nlargest(
                64,
                eligible_pool,
                key=lambda sk: (
                    1 if (sk.name in direct_prefer or _is_explicit_slash_target(sk.name, slash_tokens)) else 0,
                    bm25_scores.get(sk.name, 0.0),
                    sk.priority,
                ),
            )
            eligible_pool_map = {sk.name: sk for sk in top_eligible}
            for sk in eligible_pool:
                if sk.name in taste_named_skills or _is_explicit_slash_target(sk.name, slash_tokens):
                    eligible_pool_map[sk.name] = sk
            candidate_skills = list(eligible_pool_map.values())
        else:
            candidate_skills = eligible_pool

        catalog_n = max(1, len(all_skills))
        effective_threshold = compute_abstention_threshold(catalog_n, min_confidence_threshold)
        high_threshold = round(max(effective_threshold + 1.5, min(4.5, 2.0 + math.log(catalog_n))), 2)
        is_large_catalog = catalog_n > LARGE_CATALOG_MIN_DOCS
        direct_min_score = max(high_threshold, HIGH_CONFIDENCE_MIN_SCORE_LARGE) if is_large_catalog else high_threshold
        min_rel_margin = HIGH_CONFIDENCE_REL_MARGIN_LARGE if is_large_catalog else HIGH_CONFIDENCE_REL_MARGIN_SMALL
        min_abs_margin = HIGH_CONFIDENCE_ABS_MARGIN_LARGE if is_large_catalog else HIGH_CONFIDENCE_ABS_MARGIN_SMALL

        # Always-on Semantic Brain v2 (Neural Triage + Contrastive Multi-Facet Stage-1 + Cross-Encoder Stage-2)
        from taxonomy.semantic_brain import MAX_BRAIN_CATALOG_SKILLS, get_sibling_cluster
        is_hybrid_brain = bool(
            self.semantic_provider is not None
            and getattr(self.semantic_provider, "supports_hybrid", False)
            and (self._explicit_semantic_provider or catalog_n >= 30)
            and catalog_n <= MAX_BRAIN_CATALOG_SKILLS
        )
        hybrid_dense_sims: Dict[str, float] = {}
        hybrid_raw_pos_sims: Dict[str, float] = {}
        hybrid_rrf_scores: Dict[str, float] = {}
        hybrid_ce_logits: Dict[str, float] = {}
        hybrid_best_facets: Dict[str, str] = {}
        hybrid_focus_queries: Dict[str, str] = {}
        hybrid_cluster_map: Dict[str, str] = {}
        hybrid_clause_winner_names: Set[str] = set()
        decomposed_clauses: List[str] = []
        triage_pred: Optional[Any] = None
        hybrid_brain_ran = False
        hybrid_rescued = False
        hybrid_ce_vetoed = False

        if is_hybrid_brain:
            eligible_bm25 = sorted(
                (
                    (sk.name, bm25_scores.get(sk.name, 0.0), bm25_hits.get(sk.name, 0))
                    for sk in candidate_skills
                    if bm25_scores.get(sk.name, 0.0) > 0.0
                ),
                key=lambda x: (-x[1], -x[2], x[0]),
            )
            top_ebm = eligible_bm25[0][1] if eligible_bm25 else 0.0
            top_ebm_name = eligible_bm25[0][0] if eligible_bm25 else ""
            top_ebm_hits = eligible_bm25[0][2] if eligible_bm25 else 0
            second_ebm = eligible_bm25[1][1] if len(eligible_bm25) > 1 else 0.0
            ebm_rel_margin = ((top_ebm - second_ebm) / top_ebm) if top_ebm > 0.0 else 0.0

            has_explicit_req = bool(direct_prefer or has_real_slash_override)
            tiny_catalog_fast = catalog_n < 15 and top_ebm >= 8.0 and top_ebm_hits >= 2
            indexed_ok = (
                has_explicit_req
                or tiny_catalog_fast
                or self.semantic_provider.ensure_catalog_indexed(all_skills, catalog_hash=catalog_hash)
            )
            triage_engine = self._get_neural_triage() if (indexed_ok and not tiny_catalog_fast) else None

            if indexed_ok and not has_explicit_req and not tiny_catalog_fast and triage_engine is not None:
                try:
                    q_vec_triage = self.semantic_provider._encode_query(routing_body or effective_prompt)
                    triage_pred = triage_engine.evaluate(
                        prompt=routing_body or effective_prompt,
                        query_vec=q_vec_triage,
                        gate_reason=gate_res.reason,
                        active_embed_model_id=getattr(self.semantic_provider, "embed_model_id", None),
                        explicit_override=has_explicit_req,
                        force_route=force_route,
                    )
                except Exception:
                    triage_pred = None

                if triage_pred is not None and triage_pred.should_veto and not force_route:
                    veto_gate = GateResult(
                        should_route=False,
                        tier=0,
                        reason=triage_pred.veto_reason or "neural_triage_veto",
                        latency_ms=round((time.perf_counter() - start_time) * 1000, 3),
                    )
                    if record_telemetry:
                        from taxonomy.telemetry import telemetry
                        telemetry.record_gate(veto_gate.tier, veto_gate.should_route, veto_gate.latency_ms, veto_gate.reason)
                    return self._build_gate_bypass_result(
                        gate_res=veto_gate,
                        start_time=start_time,
                        catalog_hash=catalog_hash,
                        phase=phase,
                        direct_prefer=direct_prefer,
                        enable_triad=effective_enable_triad,
                        allow_sentry_override=effective_allow_sentry_override,
                        shadow_mode=shadow_mode,
                        speech_act=triage_pred.speech_act,
                        p_coding=triage_pred.p_coding,
                    )

                if triage_pred is not None and triage_pred.negated_intents:
                    suppressed_intents = suppressed_intents | set(triage_pred.negated_intents)
                    _elig_cache.clear()
                    candidate_skills = [sk for sk in candidate_skills if _skill_is_eligible(sk)]

            clear_lexical_lock = (
                not soft_rescue_candidate
                and not gate_res.reason.startswith("ambiguous_domain_match")
                and (triage_pred is None or triage_pred.p_coding >= 0.55)
                and top_ebm >= max(direct_min_score, 18.0)
                and top_ebm_hits >= 3
                and ebm_rel_margin >= 0.35
            )
            if indexed_ok and not has_explicit_req and not tiny_catalog_fast and not clear_lexical_lock:
                all_eligible_skills = [sk for sk in all_skills if _skill_is_eligible(sk)]
                eligible_bm25_map = {
                    sk.name: bm25_scores[sk.name]
                    for sk in all_eligible_skills
                    if bm25_scores.get(sk.name, 0.0) > 0.0
                }
                decomposed_clauses = decompose_intent_clauses(routing_body or effective_prompt)
                rerank_cap = (
                    12
                    if (len(decomposed_clauses) >= 2 or soft_rescue_candidate)
                    else (8 if catalog_n >= 300 else 10)
                )
                ret = self.semantic_provider.hybrid_multi_clause_retrieve(
                    effective_prompt,
                    decomposed_clauses,
                    all_eligible_skills,
                    eligible_bm25_map,
                    catalog_hash=catalog_hash,
                    max_rerank_pool=rerank_cap,
                )
                hybrid_dense_sims = ret.contrastive_margins
                hybrid_raw_pos_sims = ret.dense_sims
                hybrid_rrf_scores = ret.rrf_scores
                hybrid_best_facets = ret.best_facet_texts
                hybrid_focus_queries = ret.focus_queries
                hybrid_cluster_map = ret.cluster_map
                hybrid_clause_winner_names = {wn for _cl, wn, wsc in ret.clause_winners if wsc >= 0.44}

                if hybrid_dense_sims or hybrid_rrf_scores:
                    hybrid_brain_ran = True
                    dense_sorted_names = [
                        n for n, _sim in sorted(hybrid_dense_sims.items(), key=lambda kv: (-kv[1], kv[0]))
                    ]
                    dense_top3 = set(dense_sorted_names[:3])
                    req_direct_pre = max(direct_min_score, HIGH_CONFIDENCE_MIN_SCORE_LARGE) if soft_rescue_candidate else direct_min_score
                    req_rel_pre = max(min_rel_margin, HIGH_CONFIDENCE_REL_MARGIN_LARGE) if soft_rescue_candidate else min_rel_margin
                    dense_top1_name = dense_sorted_names[0] if dense_sorted_names else ""
                    dense_top1_sim = hybrid_dense_sims.get(dense_top1_name, 0.0) if dense_top1_name else 0.0
                    dense_top2_sim = hybrid_dense_sims.get(dense_sorted_names[1], 0.0) if len(dense_sorted_names) > 1 else 0.0
                    base_d1 = dense_top1_name.split(":")[-1].lower() if dense_top1_name else ""
                    d1_safe_without_ce = (
                        ("-" in base_d1 or "_" in base_d1)
                        or (triage_pred is None or triage_pred.p_coding >= 0.90)
                        or bm25_hits.get(dense_top1_name, 0) >= 2
                    )
                    decisive_dense_top1 = bool(
                        dense_top1_name
                        and len(decomposed_clauses) < 2
                        and d1_safe_without_ce
                        and (triage_pred is None or triage_pred.p_coding >= 0.85)
                        and dense_top1_sim >= 0.70
                        and (dense_top1_sim - dense_top2_sim) >= 0.05
                    )
                    unanimous_stage1_top1 = bool(
                        dense_top1_name
                        and top_ebm_name == dense_top1_name
                        and top_ebm >= 6.0
                        and top_ebm_hits >= 1
                        and dense_top1_sim >= 0.66
                        and ((dense_top1_sim - dense_top2_sim) >= 0.045 or ebm_rel_margin >= 0.25)
                        and (triage_pred is None or triage_pred.p_coding >= 0.82)
                    )
                    stage1_agreed = bool(
                        decisive_dense_top1
                        or (
                            not soft_rescue_candidate
                            and len(decomposed_clauses) < 2
                            and not gate_res.reason.startswith("ambiguous_domain_match")
                            and (
                                unanimous_stage1_top1
                                or (
                                    (triage_pred is None or triage_pred.p_coding >= 0.78)
                                    and top_ebm >= 10.0
                                    and top_ebm_hits >= 2
                                    and ebm_rel_margin >= max(0.32, req_rel_pre)
                                    and (
                                        (top_ebm_name in dense_top3 and hybrid_dense_sims.get(top_ebm_name, 0.0) >= 0.45)
                                        or (top_ebm >= 12.0 and top_ebm_hits >= 3 and ebm_rel_margin >= 0.35)
                                    )
                                    and (top_ebm >= req_direct_pre or catalog_n <= 150)
                                )
                            )
                        )
                    )

                    pool_names = list(ret.rerank_pool[:rerank_cap]) if ret.rerank_pool else sorted(
                        hybrid_rrf_scores.keys(),
                        key=lambda n: (-hybrid_rrf_scores[n], -eligible_bm25_map.get(n, 0.0), n),
                    )[:rerank_cap]
                    eligible_by_name = {sk.name: sk for sk in all_eligible_skills}
                    if self.taste_profile and not taste_is_empty and len(pool_names) < rerank_cap:
                        pool_set_r = set(pool_names)
                        for tw_name, tw_w in sorted(
                            self.taste_profile.weights.items(),
                            key=lambda kv: (-kv[1], kv[0]),
                        ):
                            if (
                                tw_w > 0.0
                                and tw_name in eligible_by_name
                                and tw_name not in pool_set_r
                                and (eligible_bm25_map.get(tw_name, 0.0) > 0.0 or hybrid_dense_sims.get(tw_name, 0.0) >= 0.45)
                            ):
                                pool_names.append(tw_name)
                                pool_set_r.add(tw_name)
                                if len(pool_names) >= rerank_cap:
                                    break
                    rerank_pool_skills = [eligible_by_name[n] for n in pool_names if n in eligible_by_name]
                    if rerank_pool_skills and not stage1_agreed:
                        hybrid_ce_logits = self.semantic_provider.rerank(
                            effective_prompt,
                            rerank_pool_skills,
                            top_k=rerank_cap,
                            best_facets=hybrid_best_facets,
                            focus_queries=hybrid_focus_queries,
                        )
                    # Merge newly surfaced semantic candidates into candidate_skills
                    strong_lexical_already = bool(top_ebm >= 12.0 and len(eligible_bm25) >= 3)
                    cand_by_name = {sk.name: sk for sk in candidate_skills}
                    for n in set(pool_names) | hybrid_clause_winner_names | {
                        name for name, sim in hybrid_dense_sims.items() if sim >= (0.54 if strong_lexical_already else 0.46)
                    }:
                        if strong_lexical_already and n not in cand_by_name:
                            ce_n = hybrid_ce_logits.get(n)
                            if n not in hybrid_clause_winner_names and (ce_n is None or ce_n < -2.2):
                                continue
                        if n not in cand_by_name and n in eligible_by_name:
                            cand_by_name[n] = eligible_by_name[n]
                    candidate_skills = list(cand_by_name.values())

        max_ce_global = max(hybrid_ce_logits.values()) if hybrid_ce_logits else None
        sorted_ce_vals = sorted(hybrid_ce_logits.values(), reverse=True) if hybrid_ce_logits else []
        second_ce_global = sorted_ce_vals[1] if len(sorted_ce_vals) > 1 else None
        triage_p_coding = triage_pred.p_coding if triage_pred is not None else 0.78
        triage_p_imp = triage_pred.p_imperative if triage_pred is not None else 0.72
        online_pref_biases: Dict[str, float] = {}
        if hybrid_brain_ran and hasattr(self.semantic_provider, "compute_online_preference_biases"):
            try:
                online_pref_biases = self.semantic_provider.compute_online_preference_biases(
                    effective_prompt,
                    candidate_names=[sk.name for sk in candidate_skills],
                )
            except Exception:
                online_pref_biases = {}

        from taxonomy.meta_scorer import CalibratedMetaScorer, extract_meta_features
        meta_scorer = self._meta_scorer or CalibratedMetaScorer()
        calibrated_probs: Dict[str, float] = {}

        for skill in candidate_skills:
            compiled = self._get_compiled(skill)
            direct_name_match = _is_direct_name_match(compiled, prompt_words, lower_prompt)
            is_ui_skill = compiled.is_ui_skill

            raw_bm = bm25_scores.get(skill.name, 0.0)
            bm_hits = bm25_hits.get(skill.name, 0)
            sim = hybrid_dense_sims.get(skill.name, 0.0)
            pos_sim = hybrid_raw_pos_sims.get(skill.name, sim)
            ce = hybrid_ce_logits.get(skill.name)

            if hybrid_ce_vetoed:
                continue

            pref_nudge = online_pref_biases.get(skill.name, 0.0)
            is_pref_sentry = is_protected_sentry(skill, allow_override=effective_allow_sentry_override) or (
                not effective_allow_sentry_override and skill.category in ("decision.review", "verification.qa")
            )
            eff_online_nudge = 0.0 if (pref_nudge < 0.0 and is_pref_sentry) else pref_nudge

            if hybrid_brain_ran:
                repo_aff = -0.4 if (soft_suppress_ui and is_ui_skill and not direct_name_match) else (
                    0.35 if (phase and phase_categories and skill.category in phase_categories) else 0.0
                )
                runner_ce = (
                    second_ce_global
                    if (ce is not None and max_ce_global is not None and ce == max_ce_global)
                    else max_ce_global
                )
                feats = extract_meta_features(
                    raw_bm25=raw_bm,
                    bm25_hits=bm_hits,
                    max_pos_sim=pos_sim,
                    contrastive_sim=sim,
                    stage2_logit=ce,
                    runner_up_stage2_logit=runner_ce,
                    p_coding=triage_p_coding,
                    p_imperative=triage_p_imp,
                    repo_affinity=repo_aff,
                    online_pref_bias=eff_online_nudge,
                    stage2_ran=bool(hybrid_ce_logits),
                )
                cal_p = meta_scorer.predict_prob(feats)
                calibrated_probs[skill.name] = cal_p
                score = cal_p * 24.0
                if skill.name in hybrid_clause_winner_names and cal_p >= (meta_scorer.abstain_thresh * 0.90):
                    # Ensure distinct-cluster multi-intent clause winners surface together near the top
                    score = max(score, 12.0 + cal_p * 6.0)
                if eff_online_nudge != 0.0:
                    score = max(0.1, score + eff_online_nudge)
                if ce is not None:
                    sel_source = "rerank"
                elif raw_bm > 0.0 and sim >= 0.35:
                    sel_source = "hybrid"
                elif sim >= 0.42:
                    sel_source = "semantic"
                else:
                    sel_source = "lexical"
            else:
                score = raw_bm
                sel_source = "lexical"
                if score > 0.0 and eff_online_nudge != 0.0:
                    score = max(0.1, score + eff_online_nudge)
                if soft_suppress_ui and is_ui_skill and not direct_name_match:
                    score = max(0.0, score - 3.0)

            relevance_hits = bm_hits + (
                1
                if (
                    hybrid_brain_ran
                    and (ce is not None or sim >= 0.38 or skill.name in hybrid_clause_winner_names)
                    and score > 0.0
                )
                else 0
            )
            if score <= 0.0 and soft_suppress_ui and is_ui_skill and not direct_name_match:
                relevance_hits = 0
            if score > 0.0:
                category_scores[skill.category] += round(score * 0.5, 2)

            # Phase affinity bonus
            if phase and phase_categories and skill.category in phase_categories and score > 0.0:
                score += 2.0

            has_taste_entry = skill.name in taste_named_skills
            has_eff_entry = skill.name in efficacy_named_skills
            lexical_hits = bm_hits
            has_real_lexical_hit = lexical_hits > 0 and raw_bm > 0.0
            block_repo_local_taste = self._is_repo_local_taste_blocked(skill, direct_prefer)

            # Direct CLI preference, explicit /slash target, or domain-aligned taste preference
            is_explicit_target = (
                (direct_prefer and skill.name in direct_prefer)
                or _is_explicit_slash_target(skill.name, slash_tokens)
            )
            if is_explicit_target and not (suppress_ui_categories and is_ui_skill and skill.name not in direct_prefer):
                if score < 4.0:
                    score += 4.0
                relevance_hits += 1
            elif relevance_hits == 0 and has_taste_entry and self.taste_profile and not block_repo_local_taste and not hybrid_brain_ran:
                is_backend_skill = skill.category.startswith(("backend.", "db.", "api."))
                domain_aligned = (
                    (is_ui_skill and any_ui_lexical_hit and has_ui_signal and not (suppress_ui_categories or soft_suppress_ui))
                    or (is_backend_skill and any_backend_lexical_hit and has_backend_signal)
                )
                if domain_aligned and self.taste_profile.get_bias(skill, direct_prefer=direct_prefer) > 0.0:
                    score += 2.0
                    relevance_hits += 1

            if relevance_hits > 0 and score > 0.0:
                base_score = score + (skill.priority / 100.0)
                if has_real_lexical_hit:
                    lexical_base_scores[skill.name] = round(raw_bm + (skill.priority / 100.0), 2)
                    lexical_hits_by_skill[skill.name] = lexical_hits
                elif hybrid_brain_ran and (ce is not None or sim >= 0.40 or skill.name in hybrid_clause_winner_names):
                    lexical_base_scores[skill.name] = round(base_score, 2)
                    lexical_hits_by_skill[skill.name] = relevance_hits

                sk_cluster_id = get_sibling_cluster(skill.name, cluster_map=hybrid_cluster_map) if hybrid_brain_ran else None
                sk_cal_prob = calibrated_probs.get(skill.name)
                sk_cont = round(sim, 4) if hybrid_brain_ran else None

                if not has_taste_entry and not has_eff_entry:
                    final_score = max(0.0, round(base_score, 2))
                    if final_score > 0.0:
                        scores[skill.name] = final_score
                    skill_score_details[skill.name] = SkillScore(
                        skill_name=skill.name,
                        base_score=final_score,
                        taste_bias=0.0,
                        efficacy_bias=0.0,
                        final_score=final_score,
                        selection_source=sel_source,
                        calibrated_prob=sk_cal_prob,
                        contrastive_margin=sk_cont,
                        cluster_id=sk_cluster_id,
                        stage2_score=ce,
                    )
                    continue

                taste_bias = 0.0

                if not ((suppress_ui_categories or soft_suppress_ui) and is_ui_skill):
                    if self.taste_profile and not taste_is_empty:
                        taste_bias = self._get_guarded_taste_bias(
                            skill,
                            direct_prefer=direct_prefer,
                            allow_sentry_override=effective_allow_sentry_override,
                        )
                    elif direct_prefer and skill.name in direct_prefer:
                        taste_bias = 3.0

                if (suppress_ui_categories or soft_suppress_ui) and is_ui_skill:
                    taste_bias = 0.0

                if hybrid_brain_ran and skill.name not in direct_prefer:
                    cal_p_sk = calibrated_probs.get(skill.name, 0.0)
                    if cal_p_sk < (meta_scorer.abstain_thresh * 0.85) and taste_bias > 0.0:
                        taste_bias = 0.0
                    elif taste_bias != 0.0:
                        taste_bias = max(-1.5, min(1.5, taste_bias))

                is_sentry = is_protected_sentry(skill, allow_override=effective_allow_sentry_override) or (
                    not effective_allow_sentry_override and skill.category in ("decision.review", "verification.qa")
                )
                if is_sentry and taste_bias < 0.0:
                    taste_bias = 0.0

                efficacy_bias = self._compute_efficacy_bias(skill.name) if has_eff_entry else 0.0
                if (suppress_ui_categories or soft_suppress_ui) and is_ui_skill:
                    efficacy_bias = 0.0
                if is_sentry and efficacy_bias < 0.0:
                    efficacy_bias = 0.0

                is_avoided = bool(
                    not taste_is_empty
                    and self.taste_profile
                    and skill.name in self.taste_profile.avoid_skills
                    and skill.name not in direct_prefer
                    and not is_sentry
                )

                raw_final = base_score + taste_bias + efficacy_bias
                final_score = 0.0 if is_avoided else max(0.0, round(raw_final, 2))

                if final_score > 0.0 and not is_avoided:
                    scores[skill.name] = final_score

                skill_score_details[skill.name] = SkillScore(
                    skill_name=skill.name,
                    base_score=round(base_score, 2),
                    taste_bias=round(taste_bias, 2),
                    efficacy_bias=round(efficacy_bias, 2),
                    final_score=round(final_score, 2),
                    selection_source=sel_source,
                    calibrated_prob=sk_cal_prob,
                    contrastive_margin=sk_cont,
                    cluster_id=sk_cluster_id,
                    stage2_score=ce,
                )

                if taste_bias != 0.0:
                    taste_applied = True
                    if skill.name in direct_prefer:
                        active_taste_source = "cli"
                    elif not active_taste_source:
                        active_taste_source = self.taste_profile.source if self.taste_profile else "user"

        bm25_rescued = False
        semantic_rescued = False
        if soft_rescue_candidate:
            if hybrid_ce_vetoed:
                scores = {}
            elif hybrid_brain_ran and scores:
                top_sem_name = max(scores.keys(), key=lambda n: (scores[n], n))
                top_cal_p = calibrated_probs.get(top_sem_name, 0.0)
                top_cont_sr = hybrid_dense_sims.get(top_sem_name, 0.0)
                base_sem = top_sem_name.split(":")[-1].lower()
                is_single_word_eng = (
                    base_sem.isalpha()
                    and len(base_sem) >= 3
                    and base_sem not in {"tdd"}
                )
                if is_single_word_eng:
                    top_ce_sr = hybrid_ce_logits.get(top_sem_name)
                    top_hits_sr = bm25_hits.get(top_sem_name, 0)
                    if not (
                        top_hits_sr >= 2
                        or (top_cont_sr >= 0.60 and top_ce_sr is not None and top_ce_sr >= -1.0)
                        or triage_p_coding >= 0.90
                    ):
                        top_cal_p = 0.0
                if (
                    triage_pred is not None
                    and triage_pred.speech_act == "casual_world_trivia"
                    and triage_p_coding < 0.72
                    and bm25_scores.get(top_sem_name, 0.0) < 10.0
                    and top_cont_sr < 0.62
                    and (hybrid_ce_logits.get(top_sem_name) is None or hybrid_ce_logits[top_sem_name] < 0.0)
                ):
                    top_cal_p = 0.0
                if (
                    (top_cal_p >= meta_scorer.abstain_thresh and triage_p_coding >= 0.30)
                    or (
                        top_cal_p >= 0.21
                        and triage_p_coding >= 0.85
                        and triage_p_imp >= 0.75
                        and top_cont_sr >= 0.48
                    )
                ):
                    hybrid_rescued = True
                    gate_res = GateResult(
                        should_route=True,
                        tier=2,
                        reason=(
                            f"semantic_brain_rescue (tier 2, top={top_sem_name}, "
                            f"p={top_cal_p:.2f}, sim={hybrid_dense_sims.get(top_sem_name, 0.0):.2f})"
                        ),
                        latency_ms=gate_res.latency_ms,
                    )
                else:
                    scores = {}

            if not hybrid_rescued and not hybrid_ce_vetoed and not hybrid_brain_ran:
                rescue_pool = [
                    (n, lexical_base_scores[n], lexical_hits_by_skill.get(n, 0))
                    for n in scores
                    if n in lexical_base_scores and lexical_hits_by_skill.get(n, 0) >= SOFT_RESCUE_MIN_HITS
                ]
                rescue_floor = (
                    SOFT_RESCUE_MIN_SCORE_LARGE
                    if is_large_catalog
                    else max(effective_threshold + 4.5, SOFT_RESCUE_MIN_SCORE_SMALL)
                )
                best_rescue = max(rescue_pool, key=lambda item: (item[1], item[2], item[0])) if rescue_pool else None
                if best_rescue is not None and best_rescue[1] >= rescue_floor:
                    bm25_rescued = True
                    eligible_rescue_names = {n for n, _sc, _hits in rescue_pool}
                    scores = {n: s for n, s in scores.items() if n in eligible_rescue_names}
                    lexical_base_scores = {n: s for n, s in lexical_base_scores.items() if n in eligible_rescue_names}
                    skill_score_details = {n: d for n, d in skill_score_details.items() if n in eligible_rescue_names}
                    category_scores = defaultdict(float)
                    for n, s in scores.items():
                        sk_obj = self.indexer.get_skill(n)
                        if sk_obj is not None:
                            category_scores[sk_obj.category] += round(s * 0.5, 2)
                    gate_res = GateResult(
                        should_route=True,
                        tier=2,
                        reason=(
                            f"bm25_soft_rescue (tier 2, top={best_rescue[0]}, "
                            f"score={best_rescue[1]:.2f}, hits={best_rescue[2]})"
                        ),
                        latency_ms=gate_res.latency_ms,
                    )
                else:
                    sem_rescued = self._run_skill_semantic_rescue(
                        effective_prompt=effective_prompt,
                        all_skills=all_skills,
                        catalog_hash=catalog_hash,
                        phase_categories=phase_categories,
                        active_fp=active_fp,
                        suppress_ui_categories=suppress_ui_categories,
                        has_agy_meta_signal=has_agy_meta_signal,
                        prompt_words=prompt_words,
                        lower_prompt=lower_prompt,
                        slash_tokens=slash_tokens,
                        direct_prefer=direct_prefer,
                        effective_allow_sentry_override=effective_allow_sentry_override,
                        effective_threshold=effective_threshold,
                        direct_min_score=direct_min_score,
                    )
                    if sem_rescued:
                        semantic_rescued = True
                        taste_applied = False
                        active_taste_source = None
                        scores = {}
                        lexical_base_scores = {}
                        skill_score_details = {}
                        category_scores = defaultdict(float)
                        for name, syn_score, _sim in sem_rescued:
                            sk_obj = self.indexer.get_skill(name)
                            if sk_obj is None:
                                continue
                            scores[name] = syn_score
                            lexical_base_scores[name] = syn_score
                            skill_score_details[name] = SkillScore(
                                skill_name=name,
                                base_score=syn_score,
                                taste_bias=0.0,
                                efficacy_bias=0.0,
                                final_score=syn_score,
                                selection_source="semantic",
                            )
                            category_scores[sk_obj.category] += round(syn_score * 0.5, 2)
                        top_sem_name, _, top_sem_sim = sem_rescued[0]
                        gate_res = GateResult(
                            should_route=True,
                            tier=2,
                            reason=f"semantic_provider_rescue (tier 2, top={top_sem_name}, sim={top_sem_sim:.2f})",
                            latency_ms=gate_res.latency_ms,
                        )
                    else:
                        if record_telemetry:
                            from taxonomy.telemetry import telemetry
                            telemetry.record_gate(gate_res.tier, gate_res.should_route, gate_res.latency_ms, gate_res.reason)
                        return self._build_gate_bypass_result(
                            gate_res=gate_res,
                            start_time=start_time,
                            catalog_hash=catalog_hash,
                            phase=phase,
                            direct_prefer=direct_prefer,
                            enable_triad=effective_enable_triad,
                            allow_sentry_override=effective_allow_sentry_override,
                            shadow_mode=shadow_mode,
                            speech_act=triage_pred.speech_act if triage_pred is not None else None,
                            p_coding=triage_pred.p_coding if triage_pred is not None else None,
                        )
            elif not hybrid_rescued:
                if record_telemetry:
                    from taxonomy.telemetry import telemetry
                    telemetry.record_gate(gate_res.tier, gate_res.should_route, gate_res.latency_ms, gate_res.reason)
                return self._build_gate_bypass_result(
                    gate_res=gate_res,
                    start_time=start_time,
                    catalog_hash=catalog_hash,
                    phase=phase,
                    direct_prefer=direct_prefer,
                    enable_triad=effective_enable_triad,
                    allow_sentry_override=effective_allow_sentry_override,
                    shadow_mode=shadow_mode,
                    speech_act=triage_pred.speech_act if triage_pred is not None else None,
                    p_coding=triage_pred.p_coding if triage_pred is not None else None,
                )

        if record_telemetry:
            from taxonomy.telemetry import telemetry
            telemetry.record_gate(gate_res.tier, gate_res.should_route, gate_res.latency_ms, gate_res.reason)

        if not scores:
            total_elapsed = (time.perf_counter() - start_time) * 1000
            config_hash = self.compute_config_hash(
                phase=phase,
                direct_prefer=direct_prefer,
                enable_triad=effective_enable_triad,
                allow_sentry_override=effective_allow_sentry_override,
            )
            return ResolutionResult(
                gate=gate_res,
                selected_skills=[],
                category_scores=category_scores,
                total_latency_ms=total_elapsed,
                taste_profile_source=active_taste_source,
                skill_scores=skill_score_details,
                confidence="none",
                confidence_score=0.0,
                margin=0.0,
                relative_margin=0.0,
                dispatch_mode="abstain",
                abstained=True,
                abstention_reason="no_matching_skills",
                catalog_hash=catalog_hash,
                config_hash=config_hash,
                shadow_mode=shadow_mode,
                shadow_skills=[],
            )

        # Calibrated Confidence & Score Margin Evaluation
        sorted_scores_desc = sorted(scores.values(), reverse=True)
        top_score = sorted_scores_desc[0]
        runner_up_score = sorted_scores_desc[1] if len(sorted_scores_desc) > 1 else 0.0
        margin = round(top_score - runner_up_score, 2)
        relative_margin = (
            1.0
            if len(sorted_scores_desc) == 1
            else (round(margin / top_score, 3) if top_score > 0 else 0.0)
        )

        # Evaluate abstention on pure lexical base scores of active (non-avoided) candidates so
        # taste/efficacy biases or avoided skills cannot push a zero/weak BM25 match across the gate.
        top_lexical_base = max((lexical_base_scores.get(n, 0.0) for n in scores), default=0.0)
        has_direct_prefer = bool(direct_prefer and any(p in scores for p in direct_prefer))
        has_explicit_slash = bool(slash_tokens and any(_is_explicit_slash_target(n, slash_tokens) for n in scores))
        has_explicit_override = has_direct_prefer or has_explicit_slash
        effective_signal = top_score if has_explicit_override else top_lexical_base

        req_direct_score = max(direct_min_score, HIGH_CONFIDENCE_MIN_SCORE_LARGE) if bm25_rescued else direct_min_score
        req_rel_margin = max(min_rel_margin, HIGH_CONFIDENCE_REL_MARGIN_LARGE) if bm25_rescued else min_rel_margin
        req_abs_margin = max(min_abs_margin, HIGH_CONFIDENCE_ABS_MARGIN_LARGE) if bm25_rescued else min_abs_margin

        active_clause_winners = {
            n for n in hybrid_clause_winner_names
            if n in scores and calibrated_probs.get(n, 0.0) >= meta_scorer.abstain_thresh
        }

        if has_explicit_override:
            confidence = "high"
            confidence_score = 1.0
            dispatch_mode = "direct"
            abstained = False
            abstention_reason = None
        elif semantic_rescued:
            confidence = "medium"
            confidence_score = round(0.50 + min(0.24, relative_margin * 0.8), 2)
            dispatch_mode = "shortlist"
            abstained = False
            abstention_reason = None
        elif hybrid_brain_ran:
            ranked_names = sorted(scores.keys(), key=lambda n: (-calibrated_probs.get(n, 0.0), -scores[n], n))
            top_name_c = ranked_names[0]
            runner_name_c = ranked_names[1] if len(ranked_names) > 1 else ""
            top_p = calibrated_probs.get(top_name_c, 0.0)
            runner_p = calibrated_probs.get(runner_name_c, 0.0) if runner_name_c else 0.0
            top_ce_c = hybrid_ce_logits.get(top_name_c)
            runner_ce_c = hybrid_ce_logits.get(runner_name_c) if runner_name_c else None
            ce_margin_c = (
                (top_ce_c - runner_ce_c)
                if (top_ce_c is not None and runner_ce_c is not None)
                else None
            )
            top_bm_c = bm25_scores.get(top_name_c, 0.0)
            runner_bm_c = bm25_scores.get(runner_name_c, 0.0) if runner_name_c else 0.0
            bm_rel_c = ((top_bm_c - runner_bm_c) / top_bm_c) if top_bm_c > 0.0 else 0.0
            clear_stage2_or_bm_separation = bool(
                (ce_margin_c is not None and ce_margin_c >= 1.8 and top_ce_c is not None and top_ce_c >= 0.0)
                or (bm_rel_c >= 0.35 and top_bm_c >= 18.0)
            )
            same_cluster_tie = bool(
                runner_name_c
                and not clear_stage2_or_bm_separation
                and get_sibling_cluster(top_name_c, cluster_map=hybrid_cluster_map)
                == get_sibling_cluster(runner_name_c, cluster_map=hybrid_cluster_map)
                and (top_p - runner_p) < 0.16
            )
            top_cluster_c = get_sibling_cluster(top_name_c, cluster_map=hybrid_cluster_map)
            strong_distinct_secondary = any(
                n != top_name_c
                and get_sibling_cluster(n, cluster_map=hybrid_cluster_map) != top_cluster_c
                and calibrated_probs.get(n, 0.0) >= 0.70
                and hybrid_ce_logits.get(n, -9.0) >= -0.5
                for n in active_clause_winners
            )
            single_composite_dominant = bool(
                not strong_distinct_secondary
                and top_p >= 0.91
                and top_ce_c is not None
                and top_ce_c >= 0.5
                and (ce_margin_c is None or ce_margin_c >= 2.2)
                and top_bm_c >= 14.0
            )
            if len(decomposed_clauses) >= 2 and len(active_clause_winners) >= 2 and not single_composite_dominant:
                # Multi-intent compound prompt: surface all distinct winning specialists via compact shortlist
                confidence = "medium"
                confidence_score = round(max(0.55, min(0.79, top_p)), 2)
                dispatch_mode = "shortlist"
                abstained = False
                abstention_reason = None
            else:
                meta_dec = meta_scorer.decide_routing(
                    top_prob=top_p,
                    runner_up_prob=runner_p,
                    top_bm25=top_bm_c,
                    top_bm25_hits=bm25_hits.get(top_name_c, 0),
                    top_pos_sim=hybrid_raw_pos_sims.get(top_name_c, 0.0),
                    top_contrastive=hybrid_dense_sims.get(top_name_c, 0.0),
                    p_coding=triage_p_coding,
                    same_cluster_tie=same_cluster_tie,
                    soft_rescue_candidate=soft_rescue_candidate,
                    explicit_override=has_explicit_override,
                    force_route=force_route,
                    allow_low_confidence=allow_low_confidence,
                    n_candidates=len(scores),
                    stage2_logit_margin=ce_margin_c,
                    stage2_top_logit=top_ce_c,
                    bm25_threshold=effective_threshold,
                    max_eligible_bm25=top_ebm,
                    p_imperative=triage_p_imp,
                )
                confidence = meta_dec.confidence
                confidence_score = meta_dec.confidence_score
                dispatch_mode = meta_dec.dispatch_mode
                abstained = meta_dec.abstained
                abstention_reason = meta_dec.abstention_reason
                if abstained:
                    scores = {}
        elif effective_signal >= req_direct_score and (
            len(sorted_scores_desc) == 1
            or (relative_margin >= req_rel_margin and margin >= req_abs_margin)
        ):
            confidence = "high"
            confidence_score = round(min(1.0, 0.80 + (relative_margin * 0.20)), 2)
            dispatch_mode = "direct"
            abstained = False
            abstention_reason = None
        elif effective_signal >= effective_threshold:
            confidence = "medium"
            confidence_score = round(0.50 + min(0.24, relative_margin * 0.8), 2)
            dispatch_mode = "shortlist"
            abstained = False
            abstention_reason = None
        else:
            confidence = "low"
            confidence_score = round(max(0.05, effective_signal / 10.0), 2)
            dispatch_mode = "abstain" if (not allow_low_confidence and not force_route) else "shortlist"
            abstained = (dispatch_mode == "abstain")
            abstention_reason = (
                f"low_confidence (lexical_base {effective_signal:.2f} < {effective_threshold:.2f})"
                if abstained
                else None
            )
            if abstained:
                scores = {}

        if abstained and hybrid_brain_ran:
            for sk_name, det in list(skill_score_details.items()):
                raw_bm_val = bm25_scores.get(sk_name, 0.0)
                if raw_bm_val > 0.0:
                    sk_meta = self.indexer.get_skill(sk_name)
                    prio_bonus = (sk_meta.priority / 100.0) if sk_meta is not None else 0.0
                    capped_lex = round(raw_bm_val + prio_bonus, 2)
                    if det.base_score > capped_lex:
                        skill_score_details[sk_name] = SkillScore(
                            skill_name=det.skill_name,
                            base_score=capped_lex,
                            taste_bias=det.taste_bias,
                            efficacy_bias=det.efficacy_bias,
                            final_score=min(det.final_score, capped_lex),
                            selection_source=det.selection_source,
                            calibrated_prob=det.calibrated_prob,
                            contrastive_margin=det.contrastive_margin,
                            cluster_id=det.cluster_id,
                            stage2_score=det.stage2_score,
                        )

        # Optional Stage-3 local SLM escalation when explicitly enabled via TAXONOMY_SLM_BACKEND
        if (
            not abstained
            and hybrid_brain_ran
            and dispatch_mode == "shortlist"
            and len(scores) >= 2
            and hasattr(self.semantic_provider, "maybe_break_tie_with_slm")
        ):
            slm_cands = [
                self.indexer.get_skill(n)
                for n in sorted(scores.keys(), key=lambda x: (-scores[x], x))[:5]
                if self.indexer.get_skill(n) is not None
            ]
            winner_slm = self.semantic_provider.maybe_break_tie_with_slm(effective_prompt, slm_cands)
            if winner_slm and winner_slm in scores:
                scores[winner_slm] = round(max(scores.values()) + 2.5, 2)

        # Candidate pruning: score dropoff margin (ISS-05) preserving multi-intent clause winners
        if scores:
            prune_floor = max(effective_threshold * 0.75, top_score * self.score_dropoff_ratio)
            scores = {
                n: s
                for n, s in scores.items()
                if s >= prune_floor
                or n in direct_prefer
                or n in active_clause_winners
                or _is_explicit_slash_target(n, slash_tokens)
            }
            if scores and hybrid_brain_ran and not has_explicit_override and len(active_clause_winners) < 2 and calibrated_probs:
                top_cal_prune = max(calibrated_probs.get(n, 0.0) for n in scores)
                top_bm_prune = max((bm25_scores.get(n, 0.0) for n in scores), default=0.0)
                top_ce_prune = max(
                    (hybrid_ce_logits[n] for n in scores if n in hybrid_ce_logits),
                    default=None,
                )
                if top_cal_prune >= 0.80:
                    bm_floor_prune = max(10.0, top_bm_prune * self.score_dropoff_ratio)
                    scores = {
                        n: s
                        for n, s in scores.items()
                        if (
                            calibrated_probs.get(n, 0.0) >= (top_cal_prune - 0.32)
                            or bm25_scores.get(n, 0.0) >= bm_floor_prune
                            or (top_ce_prune is not None and hybrid_ce_logits.get(n, -99.0) >= (top_ce_prune - 1.5))
                            or n in direct_prefer
                            or n in active_clause_winners
                            or _is_explicit_slash_target(n, slash_tokens)
                        )
                    }

        # Deterministic sort: explicit override / slash first, then score descending, then skill name ascending
        sorted_skill_names = sorted(
            scores.keys(),
            key=lambda n: (
                0 if (n in direct_prefer or _is_explicit_slash_target(n, slash_tokens)) else 1,
                -scores[n],
                n,
            ),
        )

        # Enforce conflict exclusion (conflicts_with), category locking (ISS-07), and DAG requirements (ISS-06)
        selected_skills: List[SkillMetadata] = []
        selected_names_set: Set[str] = set()
        conflicted_out: Set[str] = set()
        locked_categories: Set[str] = set()
        primary_lead_skill: Optional[SkillMetadata] = None

        # Determine effective budget (honor explicit max_skills, default to dynamic 5% formula)
        active_catalog_size = len([s for s in all_skills if s.status != "deprecated"])
        dynamic_budget = compute_dynamic_budget(active_catalog_size)
        effective_max = self.max_skills if self.max_skills is not None else dynamic_budget
        if len(decomposed_clauses) >= 2 and len(active_clause_winners) >= 2:
            effective_max = min(5, max(effective_max, len(active_clause_winners)))
        # Tier 1: single-specialist fast path cap (ISS-13)
        if gate_res.tier == 1:
            effective_max = min(effective_max, 1)

        # Note: in shortlist mode, antigravity_hook suppresses Triad partners & skips UsageTracker inflation,
        # while resolve() itself still satisfies Triad pairing API contracts when enable_triad=True.
        explicit_override_count = sum(
            1 for n in sorted_skill_names if n in direct_prefer or _is_explicit_slash_target(n, slash_tokens)
        )
        reserve_for_triad = (
            2
            if (
                effective_enable_triad
                and effective_max >= 4
                and (gate_res.tier >= 2 or (force_route and gate_res.tier != 1))
            )
            else 0
        )
        initial_lexical_cap = max(1, explicit_override_count, effective_max - reserve_for_triad)
        initial_lexical_cap = min(effective_max, initial_lexical_cap)

        for name in sorted_skill_names:
            if len(selected_skills) >= initial_lexical_cap:
                break
            if name in conflicted_out or name in selected_names_set:
                continue

            candidate = self.indexer.get_skill(name)
            if candidate is None or candidate.status == "deprecated":
                continue

            # Category locking check (ISS-07)
            if candidate.category in locked_categories:
                conflicted_out.add(name)
                continue
            if candidate.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in locked_categories for cat in VISUAL_AUTHORITY_CATEGORIES):
                conflicted_out.add(name)
                continue

            # Direct conflicts check
            if any(name in sel.conflicts_with or sel.name in candidate.conflicts_with for sel in selected_skills):
                conflicted_out.add(name)
                continue

            # Resolve transitive prerequisites via SkillDAG (ISS-06)
            try:
                prereqs = self.skill_dag.resolve_transitive_prerequisites(candidate)
            except CyclicDependencyError:
                conflicted_out.add(name)
                continue

            new_prereqs = [p for p in prereqs if p.name not in selected_names_set]

            # Verify budget constraint: candidate + all unselected prerequisites must fit
            if len(selected_skills) + len(new_prereqs) + 1 > initial_lexical_cap:
                continue

            # Verify no prerequisites have conflicts or violate category locks
            has_prereq_conflict = False
            temp_selected = list(selected_skills)
            temp_locked = set(locked_categories)
            for p in new_prereqs:
                if self._is_skill_trust_blocked(p):
                    has_prereq_conflict = True
                    break
                p_immune = is_protected_sentry(p, allow_override=effective_allow_sentry_override)
                if (
                    self.taste_profile
                    and p.name in self.taste_profile.avoid_skills
                    and p.name not in direct_prefer
                    and not p_immune
                ):
                    has_prereq_conflict = True
                    break
                if p.name in conflicted_out:
                    has_prereq_conflict = True
                    break
                if any(p.name in sel.conflicts_with or sel.name in p.conflicts_with for sel in temp_selected):
                    has_prereq_conflict = True
                    break
                if p.name in candidate.conflicts_with or candidate.name in p.conflicts_with:
                    has_prereq_conflict = True
                    break
                if p.category in temp_locked:
                    has_prereq_conflict = True
                    break
                if p.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in temp_locked for cat in VISUAL_AUTHORITY_CATEGORIES):
                    has_prereq_conflict = True
                    break
                temp_selected.append(p)
                if p.category in self.exclusive_categories or p.category in VISUAL_AUTHORITY_CATEGORIES:
                    temp_locked.add(p.category)

            if not has_prereq_conflict:
                if candidate.category in temp_locked:
                    has_prereq_conflict = True
                elif candidate.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in temp_locked for cat in VISUAL_AUTHORITY_CATEGORIES):
                    has_prereq_conflict = True

            if has_prereq_conflict:
                conflicted_out.add(name)
                continue

            # Add prerequisites first (topological prerequisite-before-dependent order)
            for p in new_prereqs:
                selected_skills.append(p)
                selected_names_set.add(p.name)
                for c in p.conflicts_with:
                    conflicted_out.add(c)
                if p.category in self.exclusive_categories or p.category in VISUAL_AUTHORITY_CATEGORIES:
                    locked_categories.add(p.category)
                if p.name not in skill_score_details:
                    p_taste = self._get_guarded_taste_bias(
                        p,
                        direct_prefer=direct_prefer,
                        allow_sentry_override=effective_allow_sentry_override,
                    )
                    p_eff = self._compute_efficacy_bias(p.name)
                    p_base = 2.0
                    p_final = round(max(0.1, p_base + p_taste + p_eff), 2)
                    skill_score_details[p.name] = SkillScore(
                        skill_name=p.name,
                        base_score=p_base,
                        taste_bias=p_taste,
                        efficacy_bias=p_eff,
                        final_score=p_final,
                        selection_source="prereq",
                    )
                    scores[p.name] = p_final

            # Add candidate
            if primary_lead_skill is None:
                primary_lead_skill = candidate
            selected_skills.append(candidate)
            selected_names_set.add(name)
            for c in candidate.conflicts_with:
                conflicted_out.add(c)
            if candidate.category in self.exclusive_categories or candidate.category in VISUAL_AUTHORITY_CATEGORIES:
                locked_categories.add(candidate.category)

        # Guardrail 2: Complementary Pod Pairing
        target_pod_size = min(effective_max, max(3, dynamic_budget))
        should_run_triad = (
            effective_enable_triad
            and (gate_res.tier >= 2 or (force_route and gate_res.tier != 1))
            and len(selected_skills) >= 1
            and len(selected_skills) < target_pod_size
        )

        if should_run_triad:
            lead_cat = (primary_lead_skill.category if primary_lead_skill else selected_skills[0].category)
            partner_roles = COMPLEMENTARY_DOMAIN_ROLES.get(lead_cat)
            if not partner_roles:
                if lead_cat.startswith(("ui.", "frontend.")):
                    partner_roles = ("frontend.engineering", "verification.qa", "orchestration.lead")
                elif lead_cat.startswith(("backend.", "db.", "api.", "security.", "ops.")):
                    partner_roles = ("orchestration.lead", "verification.qa", "decision.review")
                else:
                    partner_roles = ("orchestration.lead", "verification.qa")

            for role_cat in partner_roles:
                if len(selected_skills) >= target_pod_size or len(selected_skills) >= effective_max:
                    break
                if role_cat in locked_categories:
                    continue
                has_role_cat = any(s.category == role_cat for s in selected_skills)
                needs_qa_sentry = (
                    role_cat == "verification.qa"
                    and not any(
                        s.category == role_cat
                        and is_protected_sentry(s, allow_override=effective_allow_sentry_override)
                        for s in selected_skills
                    )
                )
                if has_role_cat and not needs_qa_sentry:
                    continue
                if role_cat in VISUAL_AUTHORITY_CATEGORIES and any(cat in locked_categories for cat in VISUAL_AUTHORITY_CATEGORIES):
                    continue

                candidates = [
                    s for s in all_skills
                    if s.category == role_cat
                    and s.status != "deprecated"
                    and (
                        not has_role_cat
                        or is_protected_sentry(s, allow_override=effective_allow_sentry_override)
                    )
                ]
                valid_candidates = []
                for cand in candidates:
                    if cand.name in selected_names_set or cand.name in conflicted_out or self._is_skill_trust_blocked(cand):
                        continue
                    if any(cand.name in sel.conflicts_with or sel.name in cand.conflicts_with for sel in selected_skills):
                        conflicted_out.add(cand.name)
                        continue
                    # Never recruit avoided skills unless explicitly preferred
                    cand_immune = is_protected_sentry(cand, allow_override=effective_allow_sentry_override)
                    if (
                        self.taste_profile
                        and cand.name in self.taste_profile.avoid_skills
                        and cand.name not in direct_prefer
                        and not cand_immune
                    ):
                        continue
                    if phase_categories and cand.category not in phase_categories:
                        continue
                    cand_compiled = self._get_compiled(cand)
                    cand_direct = _is_direct_name_match(cand_compiled, prompt_words, lower_prompt)
                    if self._is_candidate_blocked(
                        cand,
                        cand_compiled,
                        active_fp,
                        suppress_ui_categories,
                        has_agy_meta_signal,
                        prompt_words,
                        lower_prompt,
                        slash_tokens,
                        cand_direct,
                        direct_prefer,
                        suppressed_intents=suppressed_intents,
                    ):
                        continue
                    valid_candidates.append(cand)

                if valid_candidates:
                    is_sentry_role = role_cat in ("verification.qa", "decision.review")
                    valid_candidates.sort(
                        key=lambda c: (
                            0 if (is_sentry_role and is_protected_sentry(c, allow_override=effective_allow_sentry_override)) else 1,
                            -scores.get(c.name, 0.0),
                            -self._get_guarded_taste_bias(
                                c,
                                direct_prefer=direct_prefer,
                                allow_sentry_override=effective_allow_sentry_override,
                            ),
                            -(self.efficacy_tracker.get_skill_stats(c.name).win_rate if (self.efficacy_tracker and self.efficacy_tracker.get_skill_stats(c.name)) else 0.0),
                            -c.priority,
                            c.name,
                        )
                    )
                    for partner in valid_candidates:
                        # Resolve transitive prerequisites of partner
                        try:
                            partner_prereqs = self.skill_dag.resolve_transitive_prerequisites(partner)
                        except CyclicDependencyError:
                            conflicted_out.add(partner.name)
                            continue

                        new_partner_prereqs = [p for p in partner_prereqs if p.name not in selected_names_set]
                        if len(selected_skills) + len(new_partner_prereqs) + 1 > effective_max:
                            continue

                        has_p_conflict = False
                        temp_p_selected = list(selected_skills)
                        temp_p_locked = set(locked_categories)
                        for p in new_partner_prereqs:
                            if self._is_skill_trust_blocked(p):
                                has_p_conflict = True
                                break
                            p_immune = is_protected_sentry(p, allow_override=effective_allow_sentry_override)
                            if (
                                self.taste_profile
                                and p.name in self.taste_profile.avoid_skills
                                and p.name not in direct_prefer
                                and not p_immune
                            ):
                                has_p_conflict = True
                                break
                            if p.name in conflicted_out:
                                has_p_conflict = True
                                break
                            if any(p.name in sel.conflicts_with or sel.name in p.conflicts_with for sel in temp_p_selected):
                                has_p_conflict = True
                                break
                            if p.name in partner.conflicts_with or partner.name in p.conflicts_with:
                                has_p_conflict = True
                                break
                            if p.category in temp_p_locked:
                                has_p_conflict = True
                                break
                            if p.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in temp_p_locked for cat in VISUAL_AUTHORITY_CATEGORIES):
                                has_p_conflict = True
                                break
                            temp_p_selected.append(p)
                            if p.category in self.exclusive_categories or p.category in VISUAL_AUTHORITY_CATEGORIES:
                                temp_p_locked.add(p.category)

                        if not has_p_conflict:
                            if partner.category in temp_p_locked:
                                has_p_conflict = True
                            elif partner.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in temp_p_locked for cat in VISUAL_AUTHORITY_CATEGORIES):
                                has_p_conflict = True

                        if has_p_conflict:
                            conflicted_out.add(partner.name)
                            continue

                        # Add partner prerequisites first
                        for p in new_partner_prereqs:
                            selected_skills.append(p)
                            selected_names_set.add(p.name)
                            for c in p.conflicts_with:
                                conflicted_out.add(c)
                            if p.category in self.exclusive_categories or p.category in VISUAL_AUTHORITY_CATEGORIES:
                                locked_categories.add(p.category)
                            if p.name not in skill_score_details:
                                r_taste = self._get_guarded_taste_bias(
                                    p,
                                    direct_prefer=direct_prefer,
                                    allow_sentry_override=effective_allow_sentry_override,
                                )
                                r_eff = self._compute_efficacy_bias(p.name)
                                r_base = 2.0
                                r_final = round(max(0.1, r_base + r_taste + r_eff), 2)
                                skill_score_details[p.name] = SkillScore(
                                    skill_name=p.name,
                                    base_score=r_base,
                                    taste_bias=r_taste,
                                    efficacy_bias=r_eff,
                                    final_score=r_final,
                                    selection_source="prereq",
                                )
                                scores[p.name] = r_final

                        # Add partner
                        selected_skills.append(partner)
                        selected_names_set.add(partner.name)
                        for c in partner.conflicts_with:
                            conflicted_out.add(c)
                        if partner.category in self.exclusive_categories or partner.category in VISUAL_AUTHORITY_CATEGORIES:
                            locked_categories.add(partner.category)
                        if partner.name not in skill_score_details:
                            p_taste_bias = self._get_guarded_taste_bias(
                                partner,
                                direct_prefer=direct_prefer,
                                allow_sentry_override=effective_allow_sentry_override,
                            )
                            p_eff_bias = self._compute_efficacy_bias(partner.name)
                            p_base = 2.0
                            p_final = round(max(0.1, p_base + p_taste_bias + p_eff_bias), 2)
                            skill_score_details[partner.name] = SkillScore(
                                skill_name=partner.name,
                                base_score=p_base,
                                taste_bias=p_taste_bias,
                                efficacy_bias=p_eff_bias,
                                final_score=p_final,
                                selection_source="triad",
                            )
                            scores[partner.name] = p_final
                        break

        # On large catalogs (100+ skills), fill remaining slots with valid scored candidates
        if len(selected_skills) < effective_max and effective_enable_triad:
            for name in sorted_skill_names:
                if len(selected_skills) >= effective_max:
                    break
                if name in conflicted_out or name in selected_names_set:
                    continue
                cand = self.indexer.get_skill(name)
                if cand is None or cand.status == "deprecated" or self._is_skill_trust_blocked(cand):
                    continue
                cand_immune = is_protected_sentry(cand, allow_override=effective_allow_sentry_override)
                if (
                    self.taste_profile
                    and cand.name in self.taste_profile.avoid_skills
                    and cand.name not in direct_prefer
                    and not cand_immune
                ):
                    continue
                if cand.category in locked_categories:
                    conflicted_out.add(name)
                    continue
                if cand.category in VISUAL_AUTHORITY_CATEGORIES and any(cat in locked_categories for cat in VISUAL_AUTHORITY_CATEGORIES):
                    conflicted_out.add(name)
                    continue
                if any(name in sel.conflicts_with or sel.name in cand.conflicts_with for sel in selected_skills):
                    conflicted_out.add(name)
                    continue
                cand_compiled = self._get_compiled(cand)
                cand_direct = _is_direct_name_match(cand_compiled, prompt_words, lower_prompt)
                if self._is_candidate_blocked(
                    cand,
                    cand_compiled,
                    active_fp,
                    suppress_ui_categories,
                    has_agy_meta_signal,
                    prompt_words,
                    lower_prompt,
                    slash_tokens,
                    cand_direct,
                    direct_prefer,
                    suppressed_intents=suppressed_intents,
                ):
                    continue
                selected_skills.append(cand)
                selected_names_set.add(name)
                for c in cand.conflicts_with:
                    conflicted_out.add(c)
                if cand.category in self.exclusive_categories or cand.category in VISUAL_AUTHORITY_CATEGORIES:
                    locked_categories.add(cand.category)

        # Final topological sort pass: guarantees prerequisites ALWAYS precede dependents in output
        resolved_primary_skill = (
            primary_lead_skill.name
            if primary_lead_skill is not None
            else (selected_skills[0].name if selected_skills else None)
        )
        selected_skills = self.skill_dag.topological_sort(selected_skills)
        selected_names = [s.name for s in selected_skills]
        total_elapsed = (time.perf_counter() - start_time) * 1000

        attribution_id: Optional[str] = None
        if record_attribution and not shadow_mode and selected_skills and self.efficacy_tracker:
            try:
                # Per-skill attribution roles (ISS-17): lead specialist 1.0, guardrail 0.25, partner 0.5
                # Use primary_lead_skill captured before topological_sort so prerequisites never steal 1.0 weight
                lead_skill_obj = primary_lead_skill if primary_lead_skill is not None else selected_skills[0]
                lead_name = lead_skill_obj.name
                skill_weights: Dict[str, float] = {}
                for s in selected_skills:
                    if s.name == lead_name:
                        skill_weights[s.name] = 1.0
                    elif s.category == "verification.qa" or s.name in ("engineering-quality-gate", "development-director"):
                        skill_weights[s.name] = 0.25
                    else:
                        skill_weights[s.name] = 0.5

                skill_hashes = {s.name: getattr(s, "content_hash", "") for s in selected_skills}
                skill_versions = {s.name: getattr(s, "version", "1.0.0") for s in selected_skills}

                low_p = prompt.lower()
                impl_verbs = {"build", "implement", "create", "fix", "add", "write", "scaffold", "refactor", "deploy", "migrate"}
                advisory_verbs = {"audit", "review", "explain", "assess", "evaluate", "critique"}
                if "tdd" in low_p or "failing test" in low_p or "red phase" in low_p:
                    sess_mode = "tdd"
                elif getattr(lead_skill_obj, "category", "") in ("decision.review", "mentorship.learning"):
                    sess_mode = "advisory"
                elif all(getattr(s, "category", "") in ("security.blockchain", "decision.review", "mentorship.learning", "architecture.system") for s in selected_skills):
                    sess_mode = "advisory"
                elif bool(prompt_words.intersection(advisory_verbs)) and not bool(prompt_words.intersection(impl_verbs)):
                    sess_mode = "advisory"
                else:
                    sess_mode = "standard"

                eff_sess = self.efficacy_tracker.start_session(
                    skills=selected_names,
                    prompt=prompt,
                    workspace_root=self.workspace_root,
                    skill_weights=skill_weights,
                    session_mode=sess_mode,
                    skill_hashes=skill_hashes,
                    skill_versions=skill_versions,
                )
                attribution_id = eff_sess.session_id
            except Exception:
                pass

        shadow_skills: List[SkillMetadata] = []
        if shadow_mode:
            shadow_skills = list(selected_skills)
            selected_skills = []

        if record_telemetry:
            from taxonomy.telemetry import telemetry
            if shadow_mode:
                telemetry.record_shadow(
                    prompt=prompt,
                    shadow_skills=[s.name for s in shadow_skills],
                    latency_ms=total_elapsed,
                )
            else:
                telemetry.record_resolution(
                    selected_names,
                    total_elapsed,
                    taste_applied=taste_applied,
                    profile_source=active_taste_source,
                )

        catalog_hash = self.get_catalog_hash()
        config_hash = self.compute_config_hash(
            phase=phase,
            direct_prefer=direct_prefer,
            enable_triad=effective_enable_triad,
            allow_sentry_override=effective_allow_sentry_override,
        )

        return ResolutionResult(
            gate=gate_res,
            selected_skills=selected_skills,
            category_scores=category_scores,
            total_latency_ms=total_elapsed,
            taste_profile_source=active_taste_source,
            skill_scores=skill_score_details,
            attribution_id=attribution_id,
            confidence=confidence,
            confidence_score=confidence_score,
            margin=margin,
            relative_margin=relative_margin,
            dispatch_mode=dispatch_mode,
            abstained=abstained,
            abstention_reason=abstention_reason,
            catalog_hash=catalog_hash,
            config_hash=config_hash,
            shadow_mode=shadow_mode,
            shadow_skills=shadow_skills,
            primary_skill=resolved_primary_skill,
            speech_act=triage_pred.speech_act if triage_pred is not None else None,
            p_coding=triage_pred.p_coding if triage_pred is not None else None,
            decomposed_clauses=list(decomposed_clauses),
        )

    def redispatch_on_observation(
        self,
        current_result: Optional[ResolutionResult] = None,
        files_touched: Optional[List[str]] = None,
        test_passed: Optional[bool] = None,
        error_output: Optional[str] = None,
        observation: Optional[str] = None,
        phase: Optional[str] = None,
        lifecycle_state: Optional[Any] = None,
    ) -> ResolutionResult:
        """Dynamic mid-session re-dispatch responding to observations, touched files, or test failures (ISS-14)."""
        from taxonomy.lifecycle import redispatch_on_observation
        return redispatch_on_observation(
            resolver=self,
            current_result=current_result,
            files_touched=files_touched,
            test_passed=test_passed,
            error_output=error_output,
            observation=observation,
            phase=phase,
            lifecycle_state=lifecycle_state,
        )
