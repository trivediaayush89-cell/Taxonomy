"""Local CPU Semantic Brain: Distilled Skill Profiles, Cached ONNX Bi-Encoder, Hybrid RRF & Cross-Encoder Reranking.

All neural dependencies (numpy, onnxruntime, tokenizers) are loaded lazily and fail open
cleanly to pure-BM25F routing if unavailable or if cached ONNX models are not present on disk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from taxonomy.indexer import get_taxonomy_home
from taxonomy.models import SkillMetadata
from taxonomy.schema import FRONTMATTER_REGEX, extract_trigger_text

logger = logging.getLogger("taxonomy.semantic_brain")

DEFAULT_EMBED_MODEL_ID = "Qdrant/bge-small-en-v1.5-onnx-Q"
DEFAULT_RERANK_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2"

_DISTILL_VERSION = "v3"
_MAX_EMBED_TEXT_CHARS = 900
_MAX_RERANK_DOC_CHARS = 480
_DEFAULT_EMBED_MAX_LEN = 192
_DEFAULT_RERANK_MAX_LEN = 120

# Cross-stack sibling clusters so shortlists show diverse capabilities rather than duplicates
SKILL_CLUSTER_MAP: Dict[str, str] = {
    # Planning / Specification
    "to-spec": "planning",
    "to-tickets": "planning",
    "grill-me": "planning",
    "grilling": "planning",
    "writing-plans": "planning",
    "executing-plans": "planning",
    "gstack-office-hours": "planning",
    "gstack-plan-ceo-review": "planning",
    "gstack-plan-eng-review": "planning",
    "gstack-plan-design-review": "planning",
    "gstack-plan-devex-review": "planning",
    "gstack-autoplan": "planning",
    "gstack-design-consultation": "planning",
    "gstack-spec": "planning",
    "write-a-prd": "planning",
    "prd-to-plan": "planning",
    "prd-to-issues": "planning",
    "prd-to-prod": "planning",
    "brainstorming": "planning",
    # Implementation
    "implement": "implementation",
    "implement-spec": "implementation",
    # QA / Browser Testing / Verification
    "tdd": "tdd",
    "pstack-tdd": "tdd",
    "test-driven-development": "tdd",
    "gstack-qa": "qa_browser",
    "gstack-qa-only": "qa_browser",
    "gstack-browse": "qa_browser",
    "webapp-testing": "qa_browser",
    "engineering-quality-gate": "quality_gate",
    "verification-before-completion": "quality_gate",
    # Code Review / Security Diff
    "code-review": "code_review",
    "gstack-review": "code_review",
    "gstack-claude-code": "code_review",
    "gstack-codex": "code_review",
    "gstack-devex-review": "code_review",
    "gstack-test-audit": "code_review",
    "pstack-review": "code_review",
    "requesting-code-review": "code_review",
    "receiving-code-review": "code_review",
    "independent-jury": "code_review",
    "pr": "pr_release",
    "gstack-document-release": "pr_release",
    "gstack-ship": "ship_deploy",
    "gstack-land-and-deploy": "ship_deploy",
    # Debugging / Investigation
    "diagnosing-bugs": "debugging",
    "systematic-debugging": "debugging",
    "gstack-investigate": "debugging",
    "triage": "triage_issues",
    "triage-issue": "triage_issues",
    # Retro / Catchup / Recall
    "retro": "retro_recap",
    "ketchup": "retro_recap",
    "gstack-retro": "retro_recap",
    "recall": "retro_recap",
    "handoff": "handoff",
    # Prose cleanup vs UI cleanup (intentionally DISTINCT clusters!)
    "pstack-unslop": "prose_cleanup",
    "no-prose": "prose_cleanup",
    "in-your-own-words": "prose_cleanup",
    "write-a-skill": "meta_skill",
    "unslop": "ui_cleanup",
    "impeccable": "ui_design",
    "design-taste-frontend": "ui_design",
    "frontend-ui-engineering": "ui_design",
    "ui-ux-pro-max": "ui_design",
    "gstack-design-review": "ui_design",
    "gstack-make-pdf": "document_export",
    # Architecture / Domain modeling
    "codebase-design": "architecture",
    "domain-modeling": "architecture",
    "development-director": "architecture",
    "architect": "architecture",
    "improve-codebase-architecture": "architecture",
    "how": "mentorship_walkthrough",
    "why": "mentorship_walkthrough",
    "teach": "mentorship_learning",
    "code-mentor": "mentorship_learning",
    # Multi-agent / Swarm
    "swarm": "multi_agent",
    "swarm_pane": "multi_agent",
    "dispatching-parallel-agents": "multi_agent",
    "subagent-driven-development": "multi_agent",
    "gstack-pair-agent": "multi_agent",
}

# Curated semantic enrichment & negative disambiguation cues appended to local cached skill profiles
# without mutating upstream SKILL.md files.
_SKILL_PROFILE_ENRICHMENTS: Dict[str, str] = {
    "pstack-unslop": (
        "Edit and rewrite robotic AI-generated prose, essays, docs, or copy so it stops sounding like ChatGPT or an LLM; "
        "remove AI tells, em-dash clichés, filler fluff, and make writing tighter and more human."
    ),
    "no-prose": (
        "Ultra-terse direct output discipline: stop outputting essays after edits, cut verbose explanations and filler prose, "
        "and keep coding replies short, crisp, and minimal."
    ),
    "karpathy-guidelines": (
        "Surgical coding discipline: keep code changes strictly scoped to the task or ticket with minimal diff and no speculative helpers, "
        "unrequested refactors, or over-engineering."
    ),
    "no-comments": (
        "Audit source code and strip, remove, or delete obvious, redundant, noisy, or unnecessary inline comments from files."
    ),
    "automation": (
        "Schedule and configure recurring cron jobs, morning or daily automated coding workflows, background routines, and scheduled triggers."
    ),
    "gstack-qa": (
        "Test running web apps on localhost or 127.0.0.1, reproduce OAuth callback 401 errors, verify routes in browser, and fix visual or functional bugs."
    ),
    "unslop": (
        "Clean up sloppy or vibecoded frontend UI components, dead code, and layout inconsistencies in React or web apps."
    ),
    "ketchup": (
        "Software project catch-up briefing: summarize recent git commits, branches, PRs, changed files, and waiting work "
        "to fill the developer in or bring them up to speed. Software workflow only."
    ),
    "bro": (
        "Blunt software engineering co-founder mode: challenge flaky architecture or scope decisions in software builds."
    ),
    "recall": (
        "Search and retrieve past engineering sessions, git decisions, architectural notes, and agent memory in this codebase."
    ),
    "correct": (
        "Verify factual technical claims, benchmark numbers, and codebase assertions against actual source files before stating them."
    ),
    "reflect": (
        "Post-task engineering reflection to extract reusable software lessons, workflow pitfalls, and updates into memory or skills."
    ),
    "arena": (
        "Compare multiple AI coding models or technical approaches head-to-head on a software engineering prompt."
    ),
    "wizard": (
        "Interactive step-by-step developer CLI or software configuration setup flow."
    ),
    "architect": (
        "Software systems architect: evaluate SQLite vs Postgres database choices, distributed tradeoffs, ADRs, and API topology."
    ),
    "interrogate": (
        "Deep technical questioning to uncover hidden assumptions and edge cases in software specifications."
    ),
    "reframe": (
        "Reframe a stalled software engineering problem or debugging angle to find a cleaner technical design."
    ),
    "blast-radius": (
        "Pre-shipping impact analysis: trace callers, downstream services, API consumers, database or schema change ripple effects, and what else might explode or break before merging."
    ),
    "handoff": (
        "Summarize active code state, edited files, decisions, and next steps so a coworker, teammate, or fresh AI agent session can pick up where we left off."
    ),
    "diagnosing-bugs": (
        "Systematic root-cause debugging for intermittent bugs, auth race conditions, Postgres deadlocks, hung background workers, "
        "duplicate database or billing rows on retry after timeouts, OAuth callback 401 failures on localhost or 127.0.0.1, and exceptions."
    ),
    "to-spec": (
        "Synthesize loose brainstorm bullet points, discovery interview notes, or user requirements into an unambiguous buildable engineering specification document."
    ),
    "gstack-spec": (
        "Turn vague intent, brainstorm bullet points, or rough ideas into a precise, executable five-phase technical specification document."
    ),
    "to-tickets": (
        "Break an engineering specification or PRD down into small, dependency-ordered implementation tickets."
    ),
    "karpathy-autoresearch": (
        "Overnight autonomous ML training hill-climbing and scalar benchmark loop using program.md and results.tsv for validation loss experiments."
    ),
    "systematic-debugging": (
        "Methodical root-cause debugging for crashes, flakiness, race conditions, and unexpected runtime failures."
    ),
    "gstack-review": (
        "Pre-landing pull request diff and security audit checking SQL injection, XSS, IDOR, SSRF, PII leaks, auth bypass, race conditions, and structural bugs."
    ),
    "gstack-cso": (
        "Comprehensive software security audit for OWASP Top 10, PII exposure, IDOR, SSRF, XSS, SQL injection, secrets leaks, and authorization flaws."
    ),
    "code-review": (
        "Review branch or commit diffs for correctness bugs, security vulnerabilities, API contract regressions, and missing test coverage."
    ),
    "domain-modeling": (
        "Compare technology choices like SQLite vs Postgres for worker queues, weigh architectural options, formalize ADRs, and sharpen domain boundaries and terminology."
    ),
    "codebase-design": (
        "Design modular software architecture, deep abstractions, eliminate shallow pass-through wrappers, and weigh database or service trade-offs between SQLite, Postgres, or queues."
    ),
    "gstack-plan-eng-review": (
        "Engineering architecture review comparing system choices like SQLite vs Postgres, locking in data flow, worker queues, edge cases, and tests."
    ),
    "prototype": (
        "Build a quick throwaway software mockup, state model, or minimal proof-of-concept UI to test a design fast."
    ),
    "gstack-office-hours": (
        "Y Combinator style product positioning and brainstorm session to validate whether a feature solves a real user pain, sharpen wedge, and frame design before coding."
    ),
    "gstack-retro": (
        "Engineering retrospective analyzing recent git commits, shipped work, velocity, and test health across a team or branch."
    ),
    "retro": (
        "Generate a concise developer retrospective summarizing recently shipped changes, commits, and follow-up work."
    ),
    "teach": (
        "Teach and mentor developers through interactive step-by-step codebase architecture walkthroughs, mental models, and guided software explanations."
    ),
    "code-mentor": (
        "On-demand engineering mentor and code explainer: teach how codebase architecture works, answer concepts, and coach debugging or interviews."
    ),
    "sharpen": (
        "Sharpen ambiguous software specifications, product requirements, and edge-case acceptance criteria into crisp engineering constraints."
    ),
    "triage": (
        "Triage incoming GitHub issues, bug reports, or stack traces by severity, ownership, and reproduction steps in a software project."
    ),
    "grilling": (
        "Intensive Socratic design interrogation to stress-test software architecture plans and assumptions."
    ),
    "research": (
        "Inspect unfamiliar codebases, APIs, dependencies, and technical documentation before planning implementation changes."
    ),
    "implement": (
        "Implement an approved software engineering specification, feature ticket set, or plan cleanly with tests. Software development workflows only."
    ),
    "plugin": (
        "Create, install, configure, or package Antigravity IDE software plugins and MCP integrations."
    ),
    "wayfinder": (
        "Navigate large unfamiliar repositories to orient architectural entry points, data flow, and subsystem boundaries before editing."
    ),
    "statechart": (
        "Design explicit finite state machines, statecharts, and deterministic workflow transitions for complex UI or backend lifecycles."
    ),
    "wait-what": (
        "Spot hidden contradictions, confusing assumptions, and surprising edge cases in code changes, logs, or technical specs."
    ),
    "figure-it-out": (
        "Decompose ambiguous open-ended technical migrations or multi-part software problems into an auditable execution playbook."
    ),
    "gstack-make-pdf": (
        "Generate formatted PDF documents, reports, and styled exports from Markdown analysis or codebase docs using Typst or PDF tooling."
    ),
    "gstack-document-release": (
        "Update CHANGELOG, README, and release documentation accurately after shipping a branch, PR, or version bump."
    ),
    "gstack-ship": (
        "Automated release shipping workflow: merge main, run verification tests, bump VERSION and CHANGELOG, and open a pull request."
    ),
    "gstack-canary": (
        "Post-deploy live browser canary health monitoring watching console errors, page regressions, Performance Web Vitals, and production deployment verification."
    ),
    "gstack-ios-qa": (
        "Build and test SwiftUI or UIKit apps on the Xcode iOS Simulator, diagnose crashes, and verify mobile flows."
    ),
    "gstack-ios-fix": (
        "Debug and fix Swift, SwiftUI, UIKit, or Xcode build/runtime issues in iOS projects."
    ),
    "gstack-ci-audit": (
        "Audit GitHub Actions workflows for critical-path speed, runner spend, caching, concurrency, and CI bottlenecks."
    ),
    "pr": (
        "Draft a concise, high-signal GitHub pull request title and description summarizing diffs, intent, and test verification."
    ),
    "how": (
        "Walk through an unfamiliar subsystem or codebase path step-by-step to explain how execution flows, placement, and ownership work."
    ),
    "why": (
        "Investigate git history and codebase rationale to explain why existing design decisions or constraints exist."
    ),
    "swarm": (
        "Coordinate parallel multi-agent workers over shared tasks or branch workspaces in Antigravity swarms. Software multi-agent orchestration only."
    ),
    "animate": (
        "Design purposeful UI motion, CSS keyframe transitions, spring physics, and prefers-reduced-motion micro-interactions for web interfaces."
    ),
    "impeccable": (
        "Design, polish, simplify, and refine interactive web application product UI screens, typography, spacing, and visual hierarchy."
    ),
}

_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,4}\s+(?P<title>.+?)\s*$")
_SKIP_SECTION_TITLE_RE = re.compile(
    r"(?:shared\s+preamble|preamble\s*\(|askuserquestion|telemetry|completion\s+status|contributor\s+mode)",
    re.IGNORECASE,
)
_NOISE_LINE_RE = re.compile(r"^(?:```|---|===|\|)")

# Thread-safe process-wide caches for ONNX sessions & distilled profiles
_SESSION_LOCK = threading.Lock()
_EMBEDDER_SESSIONS: Dict[str, "_OnnxBiEncoder"] = {}
_RERANKER_SESSIONS: Dict[str, "_OnnxCrossEncoder"] = {}
_DISTILLED_TEXT_CACHE: Dict[Tuple[str, float, str], str] = {}


def get_sibling_cluster(skill_name: str) -> str:
    """Return canonical capability cluster for deduplication, or skill name itself if unique."""
    clean = skill_name.lower().strip()
    if ":" in clean:
        clean = clean.split(":", 1)[1]
    return SKILL_CLUSTER_MAP.get(clean, clean)


def deduplicate_siblings(
    ordered_names: Sequence[str],
    limit: int,
    max_per_cluster: int = 1,
) -> List[str]:
    """Select up to `limit` skills prioritizing distinct sibling clusters first, then extras."""
    if limit <= 0:
        return []
    picked: List[str] = []
    deferred: List[str] = []
    cluster_counts: Dict[str, int] = {}

    for name in ordered_names:
        cluster = get_sibling_cluster(name)
        count = cluster_counts.get(cluster, 0)
        if count < max_per_cluster:
            picked.append(name)
            cluster_counts[cluster] = count + 1
            if len(picked) >= limit:
                return picked
        else:
            deferred.append(name)

    for name in deferred:
        if len(picked) >= limit:
            break
        if name not in picked:
            picked.append(name)
    return picked


def _candidate_model_cache_roots() -> List[Path]:
    roots: List[Path] = []
    env_dir = os.getenv("TAXONOMY_MODELS_DIR")
    if env_dir and env_dir.strip():
        roots.append(Path(env_dir.strip()).expanduser())
    roots.append(get_taxonomy_home() / "models")
    roots.append(Path(tempfile.gettempdir()) / "fastembed_cache")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _find_local_model_dir(model_id: str) -> Optional[Path]:
    """Locate a pre-downloaded ONNX model + tokenizer.json directory locally (never downloads)."""
    hf_folder = f"models--{model_id.replace('/', '--')}"
    short_name = model_id.split("/")[-1]
    onnx_candidates = ("model_optimized.onnx", "onnx/model.onnx", "model.onnx")

    def _valid_dir(d: Path) -> Optional[Path]:
        if not d.is_dir() or not (d / "tokenizer.json").is_file():
            return None
        for rel in onnx_candidates:
            if (d / rel).is_file():
                return d
        return None

    for root in _candidate_model_cache_roots():
        if not root.is_dir():
            continue
        direct = _valid_dir(root / short_name)
        if direct is not None:
            return direct
        hf_dir = root / hf_folder / "snapshots"
        if hf_dir.is_dir():
            try:
                for snap in sorted(hf_dir.iterdir(), reverse=True):
                    valid = _valid_dir(snap)
                    if valid is not None:
                        return valid
            except OSError:
                continue
    return None


def _resolve_onnx_model_file(model_dir: Path) -> Optional[Path]:
    for rel in ("model_optimized.onnx", "onnx/model.onnx", "model.onnx"):
        candidate = model_dir / rel
        if candidate.is_file():
            return candidate
    return None


def _extract_clean_body_snippet(skill: SkillMetadata, max_chars: int = 360) -> str:
    """Read non-preamble headings and first purpose lines from SKILL.md when frontmatter is sparse."""
    if not skill.path:
        return ""
    skill_file = skill.path if skill.path.name == "SKILL.md" else skill.path / "SKILL.md"
    if not skill_file.is_file():
        return ""
    try:
        raw = skill_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""

    m = FRONTMATTER_REGEX.match(raw)
    body = raw[m.end():] if m else raw
    trig = extract_trigger_text(body)
    pieces: List[str] = []
    if trig:
        pieces.append(trig)

    # Also grab up to 3 clean headings or substantive non-boilerplate lines
    if len(" ".join(pieces)) < max_chars:
        skip = False
        in_code = False
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or not stripped or _NOISE_LINE_RE.match(stripped):
                continue
            hm = _HEADING_PREFIX_RE.match(stripped)
            if hm:
                title = hm.group("title").strip()
                skip = bool(_SKIP_SECTION_TITLE_RE.search(title))
                if not skip and len(title) >= 4:
                    pieces.append(title)
                continue
            if skip or stripped.startswith(("<!--", ">", "export ", "git ", "bun ", "npm ")):
                continue
            if len(stripped) >= 20:
                pieces.append(stripped)
            if sum(len(x) + 1 for x in pieces) >= max_chars:
                break

    text = re.sub(r"\s+", " ", " ".join(pieces)).strip()
    return text[:max_chars]


def build_distilled_skill_profile(skill: SkillMetadata) -> str:
    """Build deterministic semantic profile text prioritizing distilled capability before raw body prose."""
    cache_key = (skill.name, float(getattr(skill, "mtime", 0.0)), str(skill.path or ""))
    cached = _DISTILLED_TEXT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    base_name = skill.name.split(":", 1)[1] if ":" in skill.name else skill.name
    readable_name = base_name.replace("-", " ").replace("_", " ").strip()
    enrichment = _SKILL_PROFILE_ENRICHMENTS.get(skill.name) or _SKILL_PROFILE_ENRICHMENTS.get(base_name)

    parts: List[str] = []
    if enrichment:
        # Place distilled capability + negative boundaries FIRST so Cross-Encoder max_length never clips them!
        parts.append(f"{readable_name} [{skill.category}]: {enrichment}")
        desc = skill.description.strip()
        if desc:
            parts.append(desc[:220])
    else:
        parts.append(f"{readable_name} [{skill.category}]: {skill.description.strip()}")

    # Keep genuine atomic / 2-word domain tags; drop conversational voice-trigger sentences
    good_tags: List[str] = []
    for tag in skill.tags:
        t = tag.strip()
        if not t:
            continue
        words = re.split(r"[-\s_]+", t.lower())
        if len(words) <= 2 and t.lower() not in {"how", "why", "my", "this", "that"}:
            good_tags.append(t)
        if len(good_tags) >= 8:
            break
    if good_tags:
        parts.append("Tags: " + ", ".join(good_tags) + ".")

    trig = (getattr(skill, "trigger_text", "") or "").strip()
    if trig and len(trig) >= 24:
        parts.append(re.sub(r"\s+", " ", trig)[:260])
    elif not enrichment:
        snippet = _extract_clean_body_snippet(skill, max_chars=240)
        if snippet:
            parts.append(snippet)

    profile = re.sub(r"\s+", " ", " ".join(parts)).strip()[:_MAX_EMBED_TEXT_CHARS]
    _DISTILLED_TEXT_CACHE[cache_key] = profile
    return profile


def profile_digest(text: str) -> str:
    raw = f"{_DISTILL_VERSION}:{text}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


class _OnnxBiEncoder:
    """Direct onnxruntime + tokenizers bi-encoder wrapper with low CPU latency (<15 ms/query)."""

    def __init__(self, model_dir: Path):
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        model_file = _resolve_onnx_model_file(model_dir)
        tok_file = model_dir / "tokenizer.json"
        if model_file is None or not tok_file.is_file():
            raise FileNotFoundError(f"Missing ONNX or tokenizer.json in {model_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(6, max(2, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass

        self._np = np
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_DEFAULT_EMBED_MAX_LEN)

    def encode_single(self, text: str) -> Any:
        np = self._np
        enc = self.tokenizer.encode(text)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        out = self.session.run(None, feeds)[0]
        # CLS pooling for BGE-small-en-v1.5 + L2 normalization
        vec = out[0, 0].astype(np.float32) if out.ndim == 3 else out[0].astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def encode_batch(self, texts: Sequence[str], batch_size: int = 32) -> List[Any]:
        if not texts:
            return []
        np = self._np
        vecs: List[Any] = []
        # Use local copy of padding settings for batches without mutating encode_single fast path
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start:start + batch_size])
            encs = self.tokenizer.encode_batch(chunk)
            max_len = min(_DEFAULT_EMBED_MAX_LEN, max(len(e.ids) for e in encs))
            n = len(encs)
            ids = np.zeros((n, max_len), dtype=np.int64)
            mask = np.zeros((n, max_len), dtype=np.int64)
            type_ids = np.zeros((n, max_len), dtype=np.int64)
            for row, enc in enumerate(encs):
                ln = min(max_len, len(enc.ids))
                ids[row, :ln] = enc.ids[:ln]
                mask[row, :ln] = enc.attention_mask[:ln]
                type_ids[row, :ln] = enc.type_ids[:ln]
            feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = type_ids
            out = self.session.run(None, feeds)[0]
            cls_vecs = out[:, 0, :].astype(np.float32) if out.ndim == 3 else out.astype(np.float32)
            norms = np.linalg.norm(cls_vecs, axis=1, keepdims=True)
            normed = cls_vecs / np.maximum(norms, 1e-12)
            for row in range(n):
                vecs.append(normed[row])
        return vecs


class _OnnxCrossEncoder:
    """Direct onnxruntime + tokenizers pairwise cross-encoder reranker (~60-80ms for top-8)."""

    def __init__(self, model_dir: Path):
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        model_file = _resolve_onnx_model_file(model_dir)
        tok_file = model_dir / "tokenizer.json"
        if model_file is None or not tok_file.is_file():
            raise FileNotFoundError(f"Missing ONNX or tokenizer.json in {model_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(6, max(2, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass

        self._np = np
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_DEFAULT_RERANK_MAX_LEN)

    def score_pairs(self, query: str, docs: Sequence[str]) -> List[float]:
        if not docs:
            return []
        np = self._np
        pairs = [(query, d[:_MAX_RERANK_DOC_CHARS]) for d in docs]
        encs = self.tokenizer.encode_batch(pairs)
        max_len = min(_DEFAULT_RERANK_MAX_LEN, max(len(e.ids) for e in encs))
        n = len(encs)
        ids = np.zeros((n, max_len), dtype=np.int64)
        mask = np.zeros((n, max_len), dtype=np.int64)
        type_ids = np.zeros((n, max_len), dtype=np.int64)
        for row, enc in enumerate(encs):
            ln = min(max_len, len(enc.ids))
            ids[row, :ln] = enc.ids[:ln]
            mask[row, :ln] = enc.attention_mask[:ln]
            type_ids[row, :ln] = enc.type_ids[:ln]

        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = type_ids
        out = self.session.run(None, feeds)[0]
        if out.ndim == 2:
            logits = out[:, 0]
        else:
            logits = out.reshape(-1)
        return [float(x) for x in logits]


def _get_cached_embedder(model_id: str) -> Optional[_OnnxBiEncoder]:
    model_dir = _find_local_model_dir(model_id)
    if model_dir is None:
        return None
    key = str(model_dir)
    with _SESSION_LOCK:
        cached = _EMBEDDER_SESSIONS.get(key)
        if cached is not None:
            return cached
        try:
            inst = _OnnxBiEncoder(model_dir)
            _EMBEDDER_SESSIONS[key] = inst
            return inst
        except Exception as exc:
            logger.debug(f"Bi-encoder unavailable ({model_id}): {exc}")
            return None


def _get_cached_reranker(model_id: str) -> Optional[_OnnxCrossEncoder]:
    model_dir = _find_local_model_dir(model_id)
    if model_dir is None:
        return None
    key = str(model_dir)
    with _SESSION_LOCK:
        cached = _RERANKER_SESSIONS.get(key)
        if cached is not None:
            return cached
        try:
            inst = _OnnxCrossEncoder(model_dir)
            _RERANKER_SESSIONS[key] = inst
            return inst
        except Exception as exc:
            logger.debug(f"Cross-encoder unavailable ({model_id}): {exc}")
            return None


@dataclass
class SemanticBrainDiagnostics:
    dense_active: bool = False
    reranker_active: bool = False
    cached_vectors: int = 0
    top_ce_logit: Optional[float] = None
    top_dense_sim: float = 0.0


class LocalSemanticBrain:
    """Always-on local CPU semantic brain combining persistent vector cache, RRF fusion & cross-encoder reranking.

    Implements `score_texts(...)` for compatibility with SemanticProvider while advertising
    `supports_hybrid = True` so SkillResolver enables full Stage-1 hybrid + Stage-2 reranking.
    """

    supports_hybrid: bool = True

    def __init__(
        self,
        embed_model_id: str = DEFAULT_EMBED_MODEL_ID,
        rerank_model_id: str = DEFAULT_RERANK_MODEL_ID,
        db_path: Optional[Path] = None,
        enable_reranker: bool = True,
    ):
        self.embed_model_id = embed_model_id
        self.rerank_model_id = rerank_model_id
        self.enable_reranker = enable_reranker
        self.db_path = db_path or self._default_db_path()
        self._lock = threading.Lock()
        self._mem_matrix_key: Optional[str] = None
        self._mem_skill_names: List[str] = []
        self._mem_name_to_idx: Dict[str, int] = {}
        self._mem_matrix: Any = None  # shape (N, D) float32 L2-normalized
        self._mem_profiles: Dict[str, str] = {}
        self._unavailable_reason: Optional[str] = None
        self._query_vec_cache: Dict[str, Any] = {}
        self._rerank_cache: Dict[Tuple[str, Tuple[str, ...]], Dict[str, float]] = {}
        self._online_pref_cache_sig: Optional[Tuple[int, int]] = None
        self._online_pref_rows: List[Tuple[str, str, List[str]]] = []

    @staticmethod
    def _default_db_path() -> Path:
        if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("TAXONOMY_HOME"):
            return Path(tempfile.gettempdir()) / "taxonomy_pytest_semantic_brain.sqlite"
        return get_taxonomy_home() / "cache" / "semantic_brain.sqlite"

    def _get_embedder(self) -> Optional[_OnnxBiEncoder]:
        if self._unavailable_reason == "no_embedder":
            return None
        emb = _get_cached_embedder(self.embed_model_id)
        if emb is None:
            self._unavailable_reason = "no_embedder"
        return emb

    def _get_reranker(self) -> Optional[_OnnxCrossEncoder]:
        if not self.enable_reranker:
            return None
        return _get_cached_reranker(self.rerank_model_id)

    def _open_db(self) -> Optional[sqlite3.Connection]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=2.0)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_vectors (
                    model_id TEXT NOT NULL,
                    skill_name TEXT NOT NULL,
                    profile_hash TEXT NOT NULL,
                    profile_text TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    PRIMARY KEY (model_id, skill_name)
                )
                """
            )
            return conn
        except Exception as exc:
            logger.debug(f"Semantic brain SQLite open skipped: {exc}")
            return None

    def ensure_catalog_indexed(
        self,
        skills: Sequence[SkillMetadata],
        catalog_hash: Optional[str] = None,
    ) -> bool:
        """Load cached skill vectors from SQLite and embed only modified/new distilled profiles."""
        if not skills:
            return False
        # Guard against synchronous latency explosion on huge synthetic benchmark catalogs (>600)
        if len(skills) > 600:
            return False

        cache_sig = catalog_hash or f"n{len(skills)}"
        with self._lock:
            if self._mem_matrix_key == cache_sig and self._mem_matrix is not None and len(self._mem_skill_names) == len(skills):
                return True

            emb = self._get_embedder()
            if emb is None:
                return False

            import numpy as np  # type: ignore

            profiles: Dict[str, Tuple[str, str]] = {}
            ordered_names: List[str] = []
            for sk in skills:
                prof = build_distilled_skill_profile(sk)
                p_hash = profile_digest(prof)
                profiles[sk.name] = (p_hash, prof)
                self._mem_profiles[sk.name] = prof
                ordered_names.append(sk.name)

            existing: Dict[str, Tuple[str, Any]] = {}
            conn = self._open_db()
            if conn is not None:
                try:
                    rows = conn.execute(
                        "SELECT skill_name, profile_hash, dim, vec FROM skill_vectors WHERE model_id = ?",
                        (self.embed_model_id,),
                    ).fetchall()
                    for name, p_hash, dim, blob in rows:
                        if name in profiles and profiles[name][0] == p_hash:
                            vec = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                            existing[name] = (p_hash, vec)
                except Exception as exc:
                    logger.debug(f"Semantic brain cache read error: {exc}")

            missing_names = [n for n in ordered_names if n not in existing]
            if missing_names:
                missing_texts = [profiles[n][1] for n in missing_names]
                new_vecs = emb.encode_batch(missing_texts, batch_size=32)
                for n, vec in zip(missing_names, new_vecs):
                    existing[n] = (profiles[n][0], vec)
                if conn is not None:
                    try:
                        with conn:
                            conn.executemany(
                                """
                                INSERT OR REPLACE INTO skill_vectors
                                (model_id, skill_name, profile_hash, profile_text, dim, vec)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                [
                                    (
                                        self.embed_model_id,
                                        n,
                                        profiles[n][0],
                                        profiles[n][1],
                                        int(existing[n][1].shape[0]),
                                        existing[n][1].astype(np.float32).tobytes(),
                                    )
                                    for n in missing_names
                                    if n in existing
                                ],
                            )
                    except Exception as exc:
                        logger.debug(f"Semantic brain cache write error: {exc}")

            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

            if len(existing) != len(ordered_names):
                return False

            matrix = np.stack([existing[n][1] for n in ordered_names], axis=0).astype(np.float32)
            self._mem_matrix = matrix
            self._mem_skill_names = ordered_names
            self._mem_name_to_idx = {n: i for i, n in enumerate(ordered_names)}
            self._mem_matrix_key = cache_sig
            return True

    def _encode_query(self, prompt: str) -> Any:
        cached = self._query_vec_cache.get(prompt)
        if cached is not None:
            return cached
        emb = self._get_embedder()
        if emb is None:
            return None
        vec = emb.encode_single(prompt[:_MAX_EMBED_TEXT_CHARS])
        if len(self._query_vec_cache) > 128:
            self._query_vec_cache.clear()
        self._query_vec_cache[prompt] = vec
        return vec

    def score_texts(
        self,
        prompt: str,
        candidates: Dict[str, str],
        catalog_hash: Optional[str] = None,
    ) -> Dict[str, float]:
        """SemanticProvider-compatible cosine scoring for arbitrary prompt vs candidate text map."""
        if not prompt or not candidates:
            return {}
        emb = self._get_embedder()
        if emb is None:
            return {}
        import numpy as np  # type: ignore

        q_vec = self._encode_query(prompt)
        if q_vec is None:
            return {}

        # Fast path when all candidates are already in our cached catalog matrix
        if self._mem_matrix is not None and all(k in self._mem_name_to_idx for k in candidates):
            sims = self._mem_matrix @ q_vec
            out: Dict[str, float] = {}
            for k in candidates:
                sim = float(sims[self._mem_name_to_idx[k]])
                if sim > 0.0:
                    out[k] = round(sim, 4)
            return out

        keys = list(candidates.keys())
        texts = [candidates[k] for k in keys]
        doc_vecs = emb.encode_batch(texts, batch_size=32)
        out = {}
        for k, d_vec in zip(keys, doc_vecs):
            sim = float(np.dot(q_vec, d_vec))
            if sim > 0.0:
                out[k] = round(sim, 4)
        return out

    def dense_scores_for_skills(
        self,
        prompt: str,
        skills: Sequence[SkillMetadata],
        catalog_hash: Optional[str] = None,
    ) -> Dict[str, float]:
        """Vectorized cosine similarity against all eligible skills in <15ms (single query encode + matmul)."""
        if not prompt or not skills:
            return {}
        if not self.ensure_catalog_indexed(skills, catalog_hash=catalog_hash):
            return {}
        q_vec = self._encode_query(prompt)
        if q_vec is None or self._mem_matrix is None:
            return {}

        sims = self._mem_matrix @ q_vec
        result: Dict[str, float] = {}
        for sk in skills:
            idx = self._mem_name_to_idx.get(sk.name)
            if idx is not None:
                sim = float(sims[idx])
                if sim > 0.0:
                    result[sk.name] = round(sim, 4)
        return result

    def hybrid_rrf_scores(
        self,
        prompt: str,
        eligible_skills: Sequence[SkillMetadata],
        bm25_scores: Dict[str, float],
        catalog_hash: Optional[str] = None,
        dense_min_sim: float = 0.28,
        rrf_k: int = 40,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Stage-1 Hybrid Fusion returning (dense_sims, rrf_scores) across eligible skills."""
        dense_sims = self.dense_scores_for_skills(prompt, eligible_skills, catalog_hash=catalog_hash)
        if not dense_sims and not bm25_scores:
            return {}, {}

        eligible_names = {s.name for s in eligible_skills}
        bm25_ranked = sorted(
            ((n, sc) for n, sc in bm25_scores.items() if n in eligible_names and sc > 0.0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        dense_ranked = sorted(
            ((n, sim) for n, sim in dense_sims.items() if n in eligible_names and sim >= dense_min_sim),
            key=lambda kv: (-kv[1], kv[0]),
        )

        bm25_rank_map = {n: idx for idx, (n, _) in enumerate(bm25_ranked, start=1)}
        dense_rank_map = {n: idx for idx, (n, _) in enumerate(dense_ranked, start=1)}

        rrf: Dict[str, float] = {}
        for name in set(bm25_rank_map.keys()) | set(dense_rank_map.keys()):
            score = 0.0
            if name in bm25_rank_map:
                score += 1.0 / (rrf_k + bm25_rank_map[name])
            if name in dense_rank_map:
                score += 1.25 / (rrf_k + dense_rank_map[name])
            rrf[name] = score
        return dense_sims, rrf

    def rerank(
        self,
        prompt: str,
        candidates: Sequence[SkillMetadata],
        top_k: int = 10,
    ) -> Dict[str, float]:
        """Stage-2 Cross-Encoder reranking returning raw logits {skill_name: logit}."""
        if not prompt or not candidates or not self.enable_reranker:
            return {}
        subset = list(candidates[:top_k])
        cache_key = (prompt, tuple(sk.name for sk in subset))
        cached = self._rerank_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        reranker = self._get_reranker()
        if reranker is None:
            return {}
        docs = [build_distilled_skill_profile(sk) for sk in subset]
        try:
            logits = reranker.score_pairs(prompt, docs)
            out = {sk.name: round(float(logit), 4) for sk, logit in zip(subset, logits)}
            if len(self._rerank_cache) >= 64:
                self._rerank_cache.clear()
            self._rerank_cache[cache_key] = dict(out)
            return out
        except Exception as exc:
            logger.debug(f"Cross-encoder rerank failed: {exc}")
            return {}

    def compute_online_preference_biases(
        self,
        prompt: str,
        candidate_names: Optional[Sequence[str]] = None,
        min_sim: float = 0.65,
    ) -> Dict[str, float]:
        """Compute bounded online tie-breaking biases from historical PostToolUse shortlist adoptions."""
        if not prompt or not self.db_path.is_file():
            return {}
        emb = self._get_embedder()
        if emb is None:
            return {}
        try:
            st = self.db_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return {}

        with self._lock:
            if self._online_pref_cache_sig != sig:
                loaded: List[Tuple[str, str, List[str]]] = []
                try:
                    conn = sqlite3.connect(str(self.db_path), timeout=1.0)
                    has_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='online_preferences'"
                    ).fetchone()
                    if has_tbl:
                        rows = conn.execute(
                            "SELECT prompt, chosen_skill, skipped_skills FROM online_preferences ORDER BY id DESC LIMIT 100"
                        ).fetchall()
                        for r_prompt, chosen, skipped_json in rows:
                            try:
                                skipped = json.loads(skipped_json) if skipped_json else []
                            except Exception:
                                skipped = []
                            if r_prompt and chosen:
                                loaded.append((str(r_prompt), str(chosen), [str(s) for s in skipped if s]))
                    conn.close()
                except Exception:
                    loaded = []
                self._online_pref_rows = loaded
                self._online_pref_cache_sig = sig
            triplets = list(self._online_pref_rows)

        if not triplets:
            return {}

        q_vec = self._encode_query(prompt)
        if q_vec is None:
            return {}

        import numpy as np  # type: ignore

        allowed = set(candidate_names) if candidate_names is not None else None
        raw_biases: Dict[str, float] = {}
        for r_prompt, chosen, skipped in triplets:
            if allowed is not None and chosen not in allowed and not any(s in allowed for s in skipped):
                continue
            r_vec = self._encode_query(r_prompt)
            if r_vec is None:
                continue
            sim = float(np.dot(q_vec, r_vec))
            if sim < min_sim:
                continue
            if allowed is None or chosen in allowed:
                raw_biases[chosen] = min(1.8, raw_biases.get(chosen, 0.0) + (0.85 * sim))
            for sk in skipped:
                if allowed is None or sk in allowed:
                    raw_biases[sk] = max(-0.6, raw_biases.get(sk, 0.0) - (0.25 * sim))

        return {k: round(v, 3) for k, v in raw_biases.items() if abs(v) >= 0.05}


_GLOBAL_BRAIN_LOCK = threading.Lock()
_GLOBAL_BRAIN: Optional[LocalSemanticBrain] = None


def create_local_semantic_brain(
    force: bool = False,
) -> Optional[LocalSemanticBrain]:
    """Return cached always-on LocalSemanticBrain when local ONNX models + runtime exist, else None."""
    global _GLOBAL_BRAIN
    if not force:
        brain_flag = os.getenv("TAXONOMY_SEMANTIC_BRAIN", "").strip().lower()
        backend_flag = os.getenv("TAXONOMY_SEMANTIC_BACKEND", "").strip().lower()
        if brain_flag in {"off", "0", "false", "disabled", "none"}:
            return None
        if backend_flag in {"off", "0", "false", "disabled", "none"}:
            return None

    with _GLOBAL_BRAIN_LOCK:
        if _GLOBAL_BRAIN is not None:
            return _GLOBAL_BRAIN
        # Verify runtime imports & local cached bi-encoder model quickly before returning
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return None
        if _find_local_model_dir(DEFAULT_EMBED_MODEL_ID) is None:
            return None
        _GLOBAL_BRAIN = LocalSemanticBrain()
        return _GLOBAL_BRAIN
