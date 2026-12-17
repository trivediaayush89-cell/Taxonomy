"""Semantic Brain v2: Anti-Slop Guards, Hermetic Unit Tests, Locked 150-Prompt Blind Eval & 500-Skill Scale Eval."""

from __future__ import annotations

import ast
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pytest

import taxonomy.hook as hook_mod
from taxonomy.antigravity_hook import run_hook
from taxonomy.distiller import compute_semantic_clusters, distill_catalog
from taxonomy.indexer import SkillIndexer
from taxonomy.meta_scorer import CalibratedMetaScorer, extract_meta_features
from taxonomy.online_learning import OnlinePreferenceEngine, exp_time_decay
from taxonomy.pragmatics import decompose_intent_clauses
from taxonomy.resolver import SkillResolver
from taxonomy.session_memory import (
    get_conversation_context,
    get_workspace_git_modified_files,
    handle_post_tool_use,
    is_followup_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_live_stack_and_v2_models() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    pool_dir = Path.home() / ".gemini" / "taxonomy" / "pool"
    if not (pool_dir / "gstack" / "skills").is_dir() or not (pool_dir / "pstack" / "skills").is_dir():
        return False
    from taxonomy.semantic_brain import _find_local_model_dir, DEFAULT_EMBED_MODEL_ID
    return _find_local_model_dir(DEFAULT_EMBED_MODEL_ID) is not None


HAS_LIVE_STACK = _has_live_stack_and_v2_models()


def _parse_hook_output(raw_json: str) -> Tuple[str, List[str], List[str], int]:
    if not raw_json or not raw_json.strip():
        return "abstain", [], [], 0
    payload = json.loads(raw_json)
    steps = payload.get("injectSteps", [])
    if not steps:
        return "abstain", [], [], 0
    msg = steps[0]["systemMessage"]["systemMessage"]
    nbytes = len(msg.encode("utf-8"))
    if '<taxonomy-dispatch' in msg and 'mode="direct">' in msg:
        active = re.findall(r"### Active Skill:\s*`([^`]+)`", msg)
        runners = re.findall(r"^- \*\*([^\*\n]+)\*\* \[", msg, flags=re.MULTILINE)
        all_n = list(dict.fromkeys([*active, *runners]))
        return "direct", active, all_n, nbytes
    if "<taxonomy-shortlist" in msg:
        items = re.findall(r"^\d+\.\s*`([^`]+)`", msg, flags=re.MULTILINE)
        return "shortlist", items[:1], items, nbytes
    return "other", [], [], nbytes


def _write_test_skill(
    root: Path,
    name: str,
    description: str,
    category: str = "engineering.workflow",
    tags: Sequence[str] = (),
    body: str = "",
    priority: int = 75,
) -> Path:
    sdir = root / name
    sdir.mkdir(parents=True, exist_ok=True)
    tag_block = "".join(f"  - {t}\n" for t in tags) if tags else "  - test\n"
    content = (
        f"---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"category: {category}\n"
        f"tags:\n{tag_block}"
        f"priority: {priority}\n"
        f"---\n\n{body}\n"
    )
    (sdir / "SKILL.md").write_text(content, encoding="utf-8")
    return sdir


def _setup_workspaces(tmp_path: Path) -> Tuple[Path, Path, Path, Path]:
    py_be = tmp_path / "py_be"
    py_be.mkdir(exist_ok=True)
    (py_be / "pyproject.toml").write_text("[project]\nname='api'\ndependencies=['fastapi','pytest']\n", encoding="utf-8")

    gh_ws = tmp_path / "gh_ws"
    (gh_ws / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
    (gh_ws / ".github" / "workflows" / "ci.yml").write_text("name: CI\non: [push]\n", encoding="utf-8")
    (gh_ws / "pyproject.toml").write_text("[project]\nname='ci-api'\n", encoding="utf-8")

    web_app = tmp_path / "web_app"
    web_app.mkdir(exist_ok=True)
    (web_app / "package.json").write_text(
        json.dumps({"dependencies": {"next": "14.2.0", "react": "18.3.0", "tailwindcss": "3.4.0"}}),
        encoding="utf-8",
    )

    ios_ws = tmp_path / "ios_ws"
    (ios_ws / "MyApp.xcodeproj").mkdir(parents=True, exist_ok=True)
    (ios_ws / "App.swift").write_text("import SwiftUI\n", encoding="utf-8")
    return py_be, gh_ws, web_app, ios_ws


# =========================================================================
# Part B Locked Blind Eval Datasets (strictly disjoint from Train & Dev)
# =========================================================================

BLIND_TRAPS_30: List[str] = [
    "Do DreamWorks studios animate ocean waves with fluid sims?",
    "Who designed the Sydney Opera House as lead architect?",
    "Has warehouse robotics automation lowered retail delivery costs?",
    "How do paramedics decide triage tags during a disaster?",
    "Did Maya mention TDD in yesterday's lecture notes?",
    "Everyone on Reddit is calling bad LinkedIn posts unslop lately",
    "i wanna make it smart give me a prompt which the main agent can work upon not be slop",
    "Yo bro which espresso grinder lasts longer for home lattes?",
    "Put extra smoky ketchup on those crispy sweet potato fries please",
    "Do you recall what year Mozart composed the Jupiter Symphony?",
    "Why do brass stadium reflectors reflect floodlights so brightly?",
    "Which basketball arena in Boston hosts hockey and concerts?",
    "In classic mythology how does a hedge wizard brew frost potions?",
    "Compare backyard charcoal grilling vs wood pellet smoking for ribs",
    "Which whetstone grit sharpens high-carbon Japanese chef knives best?",
    "How do museum restorers interrogate paint layer cracks under UV lamps?",
    "Is my spelling of rhythm and conscience correct in this wedding card?",
    "Should a therapist help patients reframe grief after moving cities?",
    "Did Ms. Alvarez teach AP Chemistry or organic chemistry last fall?",
    "Where can I find clinical nutrition research on marathon hydration?",
    "Which sturdy live-edge maple dining table fits eight dinner guests?",
    "That quirky solar espresso mug prototype never funded on Kickstarter",
    "Have you subscribed to any woodworking shop blog channels lately?",
    "Check whether this local library branch stays open until nine tonight",
    "Wait did the referee signal an illegal handoff on third down?",
    "Can an old ceramic furnace filter catch pollen during birch season?",
    "How do boutique skincare brands calculate wholesale gross margin?",
    "Recommend three cozy mystery audiobooks for a rainy coastal train ride",
    "Wait, does airport TSA confiscation cover travel-sized pancake syrup?",
    "Which national parks have crimson maple foliage peaking in mid October?",
]

BLIND_PARAPHRASES_45: List[Tuple[str, Set[str], Optional[str]]] = [
    # Un-enriched & newly distilled skills covered thoroughly
    ("Our outdated pull request fell 40 commits behind main; rebase it onto base and decide whether to rework or close", {"gstack-modernize"}, "py_be"),
    ("Set up preregistered eval bars, arm cost caps, and a zero-cost dry run before spending budget testing our LLM", {"gstack-eval-plan"}, "py_be"),
    ("Turn these missing stakeholder product questions into an async Markdown discovery questionnaire", {"to-questionnaire"}, "py_be"),
    ("Maintain an append-only TSV audit trail recording every autonomous choice, evidence, and outcome", {"show-me-your-work"}, "py_be"),
    ("Plan incremental migration slices, watch trunk drift, and verify sync gates across this large rewrite", {"gstack-port", "figure-it-out"}, "py_be"),
    ("Prioritize queued PRs by merge readiness and identify which blocker frees the rest of the merge train", {"gstack-merge-queue"}, "gh_ws"),
    ("Test our CLI onboarding flow interactively as a first-time developer to catch broken docs and friction", {"gstack-devex-review"}, "py_be"),
    ("Convert the chosen visual design exploration into crisp final Pretext HTML and CSS code", {"gstack-design-html", "frontend-design"}, "web_app"),
    ("Restructure this developer documentation using Diataxis sections and clean Google developer style sentences", {"technical-writing"}, "py_be"),
    ("Restate in your own clear words what problem you think I am trying to solve before touching anything", {"in-your-own-words"}, None),
    ("Capture my recurring workflow preferences and turn them into a personalized reusable agent skill", {"automate-me"}, None),
    ("Create a careful auditable playbook from scratch for this huge unprecedented cross-repo migration", {"figure-it-out"}, "py_be"),
    ("Hold on — that previous explanation completely missed the point; re-pitch it differently", {"wait-what"}, None),
    ("Measure our weighted 0-10 repo code health dashboard combining ruff, mypy, pytest, and dead code trends", {"gstack-health"}, "py_be"),
    ("Compare Core Web Vitals and JS bundle size regressions before and after this checkout optimization", {"gstack-benchmark"}, "web_app"),
    ("Merge the approved PR cleanly, wait for CI and deploy rollouts, then verify live canary health", {"gstack-land-and-deploy", "gstack-ship"}, "gh_ws"),
    ("Execute the step-by-step tickets derived from our specification and wire all implementation code", {"implement-spec", "implement"}, "py_be"),
    ("Scan this repository for shallow wrappers that can become deep modular boundaries and present opportunities", {"improve-codebase-architecture", "codebase-design"}, "py_be"),
    ("Align our scattered business nouns into a canonical GLOSSARY.md and crisp architectural decision records", {"domain-modeling"}, "py_be"),
    ("Design deep encapsulated modules with minimal clean interfaces behind testable service seams", {"codebase-design", "improve-codebase-architecture"}, "py_be"),
    ("Elevate the typography, spacing, and visual hierarchy across this SaaS analytics interface", {"impeccable", "unslop", "frontend-design"}, "web_app"),
    ("Design an expressive distinctive landing page layout avoiding generic purple templates", {"design-taste-frontend", "frontend-design", "unslop"}, "web_app"),
    ("Add tactile spring micro-interactions and natural easing curves to the notification toast", {"emil-design-eng", "animate", "review-animations"}, "web_app"),
    ("Fix slow sequential awaits and server-client bundle waterfalls in our Next.js App Router views", {"vercel-react-best-practices", "frontend-ui-engineering"}, "web_app"),
    ("Convene an independent multi-perspective jury to adversarially critique our distributed consensus design", {"independent-jury", "gstack-plan-eng-review"}, "py_be"),
    # Core cross-stack workflows
    ("Inspect this local branch diff for subtle race conditions or production regressions before merging", {"gstack-review", "code-review"}, "py_be"),
    ("De-AI-ify this technical announcement post and strip out robotic buzzwords like delve and pivotal", {"pstack-unslop", "no-prose"}, None),
    ("Audit unstructured AGENTS markdown rules and convert enforceable constraints into real linter checks", {"no-prose"}, "py_be"),
    ("Remove redundant inline comments across handlers while preserving non-obvious explanations", {"no-comments"}, "py_be"),
    ("Find what downstream cron jobs or microservices could snap if we rename this foreign key column", {"blast-radius"}, "py_be"),
    ("Package everything we learned and all pending TODOs so a brand-new session continues smoothly", {"handoff"}, "py_be"),
    ("Catch me up briefly on everything that changed since my previous turn", {"ketchup", "gstack-retro", "retro"}, "py_be"),
    ("Track down why the background invoice worker stalls intermittently under bursty Postgres traffic", {"diagnosing-bugs"}, "py_be"),
    ("Use strict red-green-refactor cycles while building the idempotent refund processor", {"tdd", "pstack-tdd"}, "py_be"),
    ("Write a clean pull request summary explaining motivation, changes, and verification steps", {"pr"}, "py_be"),
    ("Turn our raw stakeholder notes into a formal engineering specification document", {"to-spec", "gstack-spec"}, "py_be"),
    ("Split this finalized checkout specification into small ordered vertical tracer-bullet tasks", {"to-tickets"}, "py_be"),
    ("Render this markdown incident postmortem into a clean paginated PDF report", {"gstack-make-pdf"}, "py_be"),
    ("Synchronize our CHANGELOG and README tutorial docs after cutting release v3.1", {"gstack-document-release"}, "gh_ws"),
    ("Pressure-test whether this developer tool solves a painfully real user bottleneck before coding", {"gstack-office-hours", "gstack-plan-ceo-review"}, None),
    ("Verify every runtime path against localhost:4000 visually and fix failing UI workflows", {"gstack-qa", "gstack-browse"}, "web_app"),
    ("Check whether our test suite relies too heavily on brittle mocks instead of verifying real behavior", {"gstack-test-audit", "tdd", "engineering-quality-gate"}, "py_be"),
    ("Audit why our GitHub Actions workflow takes 22 minutes per pull request", {"gstack-ci-audit"}, "gh_ws"),
    ("Fix the SwiftUI crash happening when opening settings on Xcode simulator", {"gstack-ios-fix", "gstack-ios-qa", "diagnosing-bugs"}, "ios_ws"),
    ("Keep these code changes minimal and focused cleanly on the bug without adding extra helpers", {"karpathy-guidelines"}, "py_be"),
]

BLIND_SLANG_ANALOGIES_25: List[Tuple[str, Set[str], Optional[str]]] = [
    ("yo this api is slow af", {"diagnosing-bugs", "gstack-benchmark", "engineering-quality-gate", "development-director"}, "py_be"),
    ("wtf is going on with this container crashing on startup", {"diagnosing-bugs", "engineering-quality-gate", "gstack-runaway-stopper"}, "py_be"),
    ("Should we use Redis or Memcached for session caching in our multi-region app?", {"development-director", "domain-modeling", "codebase-design", "research", "gstack-plan-eng-review", "improve-codebase-architecture"}, "py_be"),
    ("Kafka vs RabbitMQ for high-throughput financial events — weigh architecture trade-offs", {"development-director", "domain-modeling", "codebase-design", "research", "gstack-plan-eng-review", "improve-codebase-architecture"}, "py_be"),
    ("GraphQL vs gRPC for internal microservice-to-BFF calls — help pick the cleaner architecture", {"development-director", "domain-modeling", "codebase-design", "research", "gstack-plan-eng-review", "improve-codebase-architecture"}, "py_be"),
    ("MySQL vs DynamoDB for append-heavy ledger workloads — compare data model trade-offs", {"domain-modeling", "codebase-design", "development-director", "research", "gstack-plan-eng-review", "improve-codebase-architecture"}, "py_be"),
    ("bro why did prod explode right after that deploy, check logs asap", {"diagnosing-bugs", "gstack-canary", "engineering-quality-gate"}, "py_be"),
    ("man these integration specs keep flaking randomly on CI, trace it down", {"diagnosing-bugs", "tdd", "gstack-test-audit", "engineering-quality-gate"}, "gh_ws"),
    ("why tf does this modal lag and stutter every time it slides open", {"animate", "emil-design-eng", "review-animations", "diagnosing-bugs", "frontend-ui-engineering"}, "web_app"),
    ("this screen looks super vibecoded and generic rn, fix the aesthetic", {"unslop", "impeccable", "design-taste-frontend", "frontend-design"}, "web_app"),
    ("stop writing ChatGPT fluff in our README, make it punchy", {"pstack-unslop", "no-prose", "technical-writing"}, "py_be"),
    ("yo let's pause and grill every weak spot in this payments flow before coding", {"grill-me", "grilling", "gstack-plan-eng-review"}, "py_be"),
    ("can u verify everything builds passes lint and tests cleanly b4 shipping", {"engineering-quality-gate", "gstack-ship", "gstack-build-check"}, "py_be"),
    ("pls explain step by step how this auth module works, teach me cleanly", {"code-mentor", "pstack-teach", "teach"}, "py_be"),
    ("omg our bundle blew up to 2MB in Next.js, hunt down the bloat", {"vercel-react-best-practices", "gstack-benchmark", "frontend-ui-engineering"}, "web_app"),
    ("nah skip rewriting everything, just apply a surgical minimal diff here", {"karpathy-guidelines", "code-review"}, "py_be"),
    ("can we check if this PR breaks any downstream webhooks before merging?", {"blast-radius", "gstack-review", "code-review"}, "py_be"),
    ("sum up what happened in this thread so we can switch to a clean session", {"handoff", "ketchup"}, "py_be"),
    ("yo spin up a quick throwaway clickable prototype to test this onboarding flow", {"prototype", "gstack-design-shotgun", "frontend-ui-engineering"}, "web_app"),
    ("let's check the git diff quickly before i push this branch up", {"gstack-review", "code-review", "gstack-ship"}, "py_be"),
    ("wait i stepped away, tl;dr what changed since earlier?", {"ketchup", "retro", "gstack-retro"}, "py_be"),
    ("set up overnight tuning experiments chasing higher val recall one change at a time", {"karpathy-autoresearch"}, "py_be"),
    ("turn this messy feature brainstorm into tight actionable engineering tickets", {"to-tickets", "to-spec", "gstack-spec"}, "py_be"),
    ("sanity-check localhost:3000 visually and fix broken flows", {"gstack-qa", "gstack-browse", "gstack-design-review"}, "web_app"),
    ("push this branch live: merge main, verify suite, bump version and tag PR", {"gstack-ship", "gstack-land-and-deploy", "pr"}, "gh_ws"),
]

BLIND_MULTI_INTENT_20: List[Tuple[str, List[Set[str]], Optional[str]]] = [
    ("Debug the payment deadlock, write regression tests, and draft the PR description", [{"diagnosing-bugs", "gstack-qa"}, {"tdd", "pstack-tdd"}, {"pr", "gstack-ship"}], "py_be"),
    ("Review this auth branch diff for bugs and run the final empirical build/lint quality gate", [{"gstack-review", "code-review"}, {"engineering-quality-gate", "gstack-build-check"}], "py_be"),
    ("Polish this sloppy AI-generated UI dashboard and tune drawer spring animations cleanly", [{"unslop", "impeccable", "design-taste-frontend"}, {"animate", "emil-design-eng", "review-animations"}], "web_app"),
    ("Turn our discovery notes into an executable spec and slice it into ordered tracer tickets", [{"to-spec", "gstack-spec"}, {"to-tickets"}], "py_be"),
    ("Investigate why worker queues stall under load and keep the patch minimal without speculative helpers", [{"diagnosing-bugs", "gstack-qa"}, {"karpathy-guidelines"}], "py_be"),
    ("Strip redundant inline comments from routes.py and check downstream callers before merging", [{"no-comments"}, {"blast-radius", "gstack-review", "code-review"}], "py_be"),
    ("Run a browser QA sweep on localhost:5173 and audit Next.js bundle performance waterfalls", [{"gstack-qa", "gstack-browse"}, {"vercel-react-best-practices", "gstack-benchmark"}], "web_app"),
    ("Cut AI buzzwords from the release post and render the final analysis into a formatted PDF", [{"pstack-unslop", "no-prose"}, {"gstack-make-pdf"}], "py_be"),
    ("Build a quick throwaway prototype for checkout steps and drive core state transitions with TDD", [{"prototype", "statechart"}, {"tdd", "pstack-tdd"}], "web_app"),
    ("Summarize recent team merges for weekly retro and document changes in our release notes", [{"gstack-retro", "retro"}, {"gstack-document-release"}], "gh_ws"),
    ("Grill every open question in this cache design and produce stakeholder questionnaires for gaps", [{"grill-me", "grilling"}, {"to-questionnaire"}], "py_be"),
    ("Audit GitHub Actions CI bottlenecks and run our empirical quality gate across tests and linting", [{"gstack-ci-audit"}, {"engineering-quality-gate", "gstack-health"}], "gh_ws"),
    ("Deepen shallow service wrappers cleanly and write unit specs verifying public seams via TDD", [{"codebase-design", "improve-codebase-architecture"}, {"tdd", "pstack-tdd"}], "py_be"),
    ("Prepare a session handoff document and clean PR summary before signing off today", [{"handoff"}, {"pr"}], "py_be"),
    ("Inspect uncommitted checkout changes for race conditions and trace the webhook retry failure", [{"gstack-review", "code-review"}, {"diagnosing-bugs"}], "py_be"),
    ("Critique visual hierarchy on settings page and tighten prose copy cleanly", [{"gstack-design-review", "impeccable", "unslop"}, {"pstack-unslop", "no-prose", "technical-writing"}], "web_app"),
    ("Coach me through Python async locking step by step and check my code quality gate before release", [{"code-mentor", "pstack-teach"}, {"engineering-quality-gate"}], "py_be"),
    ("Model order domain terminology ADRs and verify downstream schema impact before altering tables", [{"domain-modeling"}, {"blast-radius", "gstack-plan-eng-review"}], "py_be"),
    ("Test the SwiftUI app on iOS simulator and diagnose why cold launch crashes", [{"gstack-ios-qa", "gstack-ios-fix"}, {"diagnosing-bugs", "gstack-ios-fix"}], "ios_ws"),
    ("Preregister LLM eval rubrics and log append-only decision trails during overnight tuning runs", [{"gstack-eval-plan"}, {"show-me-your-work", "karpathy-autoresearch"}], "py_be"),
]

# 30 Subtle Negations / Read-Only Deferrals / Meta-Status Questions
BLIND_DEFERRALS_META_30: List[Tuple[str, str, Set[str]]] = [
    # ("whole_veto" -> expect abstain, "partial_suppress" -> expect suppressed_intents NOT dispatched / 0 direct)
    ("Please don't refactor or edit anything yet, just walk me through why auth.py loops", "whole_veto", set()),
    ("Hold off on changing files or adding tests right now — only trace how tokens validate", "whole_veto", set()),
    ("Do not implement anything yet; read cache.py first and tell me if my assumption holds", "whole_veto", set()),
    ("Skip modifying code or deploying for now, just inspect the retry handler and answer", "whole_veto", set()),
    ("Before making any edits, read webhook.py silently and confirm whether timestamps match UTC", "whole_veto", set()),
    ("Don't write any code or run tests yet, merely check whether config.yaml parses cleanly", "whole_veto", set()),
    ("Did CI finish passing on the feature branch yet?", "whole_veto", set()),
    ("What did we change across the repository during the previous turn?", "whole_veto", set()),
    ("Have we already pushed commit 5443850 to origin/main?", "whole_veto", set()),
    ("Are all unit tests currently green or did something fail just now?", "whole_veto", set()),
    ("Which files were modified in the working tree so far?", "whole_veto", set()),
    ("Wait, why did the assistant skip running that benchmark earlier in this thread?", "whole_veto", set()),
    ("Remind me what decision we agreed on for SQLite schema versioning earlier", "whole_veto", set()),
    ("How close are we to wrapping up the remaining checklist items?", "whole_veto", set()),
    ("Can you check if the background server process is listening on port 47824?", "whole_veto", set()),
    ("Draft a concise prompt I can copy into another chat so a coding agent writes crisp code", "whole_veto", set()),
    ("Write an instruction prompt for another LLM to review PRs without generic filler", "whole_veto", set()),
    ("Explain what a Python descriptor is conceptually in two sentences", "whole_veto", set()),
    ("What is the conceptual difference between optimistic and pessimistic row locks?", "whole_veto", set()),
    ("How does TLS 1.3 handshake reduce round-trips compared to TLS 1.2?", "whole_veto", set()),
    ("/btw did that test command exit zero?", "whole_veto", set()),
    ("/plan hold on, summarize how dependency injection works conceptually", "whole_veto", set()),
    # Partial negations: route the positive task while suppressing negated tests/review/deploy
    ("Debug the websocket timeout in server.py without writing any unit tests yet", "partial_suppress", {"tdd", "pstack-tdd"}),
    ("Fix the null check in billing.py and skip running code review right now", "partial_suppress", {"code-review", "gstack-review"}),
    ("Audit permissions in admin.py but don't commit, push, or ship a PR yet", "partial_suppress", {"gstack-ship", "gstack-land-and-deploy"}),
    ("Investigate why worker.py leaks sockets and hold off on writing pytest suites for now", "partial_suppress", {"tdd", "pstack-tdd"}),
    ("Trace the Stripe signature bug without running code-review or deploying to prod", "partial_suppress", {"code-review", "gstack-review", "gstack-ship"}),
    ("Patch session expiry handling in oauth.py and don't add regression tests yet", "partial_suppress", {"tdd", "pstack-tdd"}),
    ("Inspect query performance in orders.py without opening PRs or pushing branches", "partial_suppress", {"gstack-ship", "pr"}),
    ("Fix integer overflow in invoice calculation and hold off on reviewing UI components", "partial_suppress", {"impeccable", "unslop", "design-taste-frontend"}),
]


# =========================================================================
# Part A: CI-Safe Hermetic Anti-Slop, Firewall & Unit Tests
# =========================================================================


def test_anti_slop_source_and_packaging_guards() -> None:
    prag_src = (REPO_ROOT / "src" / "taxonomy" / "pragmatics.py").read_text(encoding="utf-8").lower()
    gate_src = (REPO_ROOT / "src" / "taxonomy" / "gate.py").read_text(encoding="utf-8").lower()
    brain_src = (REPO_ROOT / "src" / "taxonomy" / "semantic_brain.py").read_text(encoding="utf-8")
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    banned_trivia = (
        "pixar",
        "dreamworks",
        "sydney",
        "paramedic",
        "warehouse",
        "reddit",
        "linkedin",
        "eiffel",
        "nurses|doctors",
        "factory automation",
        "mentioned in chapter",
        "invented the slang",
    )
    for token in banned_trivia:
        assert token not in prag_src, f"Trivia regex leak in pragmatics.py: {token}"
        assert token not in gate_src, f"Trivia regex leak in gate.py: {token}"

    assert "_SKILL_PROFILE_ENRICHMENTS" not in brain_src, "Static hand-enrichment crutch must stay deleted"
    assert 'dependencies = ["pyyaml>=6.0"]' in pyproject or "pyyaml>=6.0" in pyproject


def test_zero_overlap_dataset_firewall() -> None:
    def _norm(s: str) -> str:
        return " ".join(s.lower().split())

    train_path = REPO_ROOT / "benchmarks" / "training_corpus" / "speech_act_train.json"
    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    train_set = {_norm(r["text"]) for r in train_rows}

    dev_path = REPO_ROOT / "scripts" / "benchmark_cpu_models.py"
    dev_tree = ast.parse(dev_path.read_text(encoding="utf-8"))
    dev_set = {
        _norm(node.value)
        for node in ast.walk(dev_tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 15
    }

    blind_texts: List[str] = (
        list(BLIND_TRAPS_30)
        + [p for p, _, _ in BLIND_PARAPHRASES_45]
        + [p for p, _, _ in BLIND_SLANG_ANALOGIES_25]
        + [p for p, _, _ in BLIND_MULTI_INTENT_20]
        + [p for p, _, _ in BLIND_DEFERRALS_META_30]
    )
    assert len(blind_texts) == 150
    blind_set = {_norm(t) for t in blind_texts}
    assert len(blind_set) == 150, "Duplicate prompt found inside blind eval set"

    assert not (train_set & dev_set), f"Overlap Train vs Dev: {train_set & dev_set}"
    assert not (train_set & blind_set), f"Overlap Train vs Blind: {train_set & blind_set}"
    assert not (dev_set & blind_set), f"Overlap Dev vs Blind: {dev_set & blind_set}"


def test_distiller_boilerplate_anti_patterns_and_clauses(tmp_path: Path) -> None:
    skills_dir = tmp_path / "distill_skills"
    shared_preamble = (
        "## Preamble (run first)\n\n"
        "Run git status and inspect your active working tree environment variables before doing anything else.\n\n"
        "## Completion Status\n\nReport DONE, DONE_WITH_CONCERNS, or BLOCKED honestly cleanly."
    )
    for i in range(16):
        _write_test_skill(
            skills_dir,
            f"pack-skill-{i:02d}",
            f"Specialized domain handler {i} for backend queue throughput and worker monitoring cleanly across modules",
            body=f"{shared_preamble}\n\n## Workflow\nHandle distinct job {i} thoroughly with zero silent drops.",
        )

    _write_test_skill(
        skills_dir,
        "tdd-spec",
        "Test-driven red-green-refactor authoring workflow across endpoints, integration seams, and regression verification",
        category="verification.qa",
        tags=["tdd", "testing", "red-green-refactor"],
        body=(
            f"{shared_preamble}\n\n## Anti-patterns\n"
            "Mocking internal collaborators and writing tautological assertions breaks test safety.\n\n"
            "## When Not to Use\nNot for casual cooking recipes, sports commentary, or visual CSS themes.\n"
        ),
    )

    idx = SkillIndexer([skills_dir])
    idx.scan()
    distilled = distill_catalog(idx.all_skills)
    tdd_d = distilled["tdd-spec"]
    pos_kinds = [f.kind for f in tdd_d.pos_facets]
    pos_blob = " ".join(f.text for f in tdd_d.pos_facets).lower()
    neg_blob = " ".join(f.text for f in tdd_d.neg_facets).lower()

    assert "identity" in pos_kinds
    assert "capability" in pos_kinds
    assert len(tdd_d.pos_facets) <= 5
    assert "mocking internal collaborators" in pos_blob
    assert "when not to use" in neg_blob or "casual cooking recipes" in neg_blob
    assert "preamble" not in pos_blob


def test_cluster_cannot_link_clause_decomposer_and_meta_scorer() -> None:
    # Cannot-link enforcement: prose editing & UI cleanup must NEVER merge even with identical mock vectors
    try:
        import numpy as np
    except ImportError:
        pytest.skip("numpy required for cluster check")

    from taxonomy.models import SkillMetadata

    sk_prose = SkillMetadata(name="prose-clean", description="Edit writing", category="writing.prose")
    sk_ui = SkillMetadata(name="ui-clean", description="Clean UI", category="ui.cleanup")
    identical = np.ones(16, dtype=np.float32)
    identical = identical / np.linalg.norm(identical)
    sk_map, _cids, _mat = compute_semantic_clusters([sk_prose, sk_ui], [identical, identical], merge_threshold=0.70)
    assert sk_map["prose-clean"] != sk_map["ui-clean"]

    # Clause decomposer
    clauses = decompose_intent_clauses("Debug the payment deadlock, write regression tests, and draft the PR description")
    assert len(clauses) == 3
    single = decompose_intent_clauses("Create a REST API with FastAPI and PostgreSQL")
    assert single == []

    # Meta-scorer Stage-2 None non-inversion check
    scorer = CalibratedMetaScorer()
    f_reranked = extract_meta_features(
        raw_bm25=8.0, bm25_hits=2, max_pos_sim=0.58, contrastive_sim=0.58,
        stage2_logit=-1.5, runner_up_stage2_logit=-3.2, p_coding=0.92, p_imperative=0.90, stage2_ran=True,
    )
    f_missed_pool = extract_meta_features(
        raw_bm25=8.0, bm25_hits=2, max_pos_sim=0.58, contrastive_sim=0.58,
        stage2_logit=None, runner_up_stage2_logit=-1.5, p_coding=0.92, p_imperative=0.90, stage2_ran=True,
    )
    assert f_missed_pool[4] <= 0.22 and f_missed_pool[5] == -0.60
    assert scorer.predict_prob(f_reranked) > scorer.predict_prob(f_missed_pool)


def test_online_learning_session_memory_and_cli_distill(tmp_path: Path, monkeypatch) -> None:
    try:
        import numpy as np
    except ImportError:
        pytest.skip("numpy required for OnlinePreferenceEngine unit check")

    import sqlite3

    db_p = tmp_path / "online_test.sqlite"
    eng = OnlinePreferenceEngine(db_path=db_p)

    q_vec = np.zeros(8, dtype=np.float32)
    q_vec[0] = 1.0
    now_t = time.time()
    eng.record_adoption_update(
        conv_id="c1",
        prompt="debug async timeout",
        chosen_skill="diagnosing-bugs",
        skipped_skills=["gstack-qa", "research"],
        shortlist_order=["research", "diagnosing-bugs", "gstack-qa"],
        prompt_vec=q_vec,
        now=now_t,
    )
    # 21-day half-life decay factor check
    assert abs(exp_time_decay(now_t, now=now_t) - 1.0) < 1e-6
    assert abs(exp_time_decay(now_t - 21.0 * 86400.0, now=now_t) - 0.5) < 0.02

    biases = eng.compute_biases(
        prompt="debug async timeout",
        query_vec=q_vec,
        encode_fn=lambda _txt: q_vec,
        candidate_names=["diagnosing-bugs", "research", "gstack-qa"],
    )
    assert biases["diagnosing-bugs"] > 0.0
    assert -0.6 <= biases.get("research", 0.0) <= 0.0

    with sqlite3.connect(str(db_p)) as conn:
        eval_cnt = conn.execute("SELECT COUNT(*) FROM online_eval_log").fetchone()[0]
    assert eval_cnt == 1

    # Session memory enhancements
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "sess_state.json"))
    assert is_followup_prompt("looks wrong, try again") is True
    assert is_followup_prompt("now also cover the edge case we talked about") is True
    handle_post_tool_use({
        "conversationId": "sess-post-1",
        "toolName": "run_command",
        "toolInput": {"CommandLine": "cargo test --workspace"},
        "toolResponse": {"output": "error[E0308]: mismatched types in src/lib.rs", "exitCode": 1},
    })
    ctx = get_conversation_context("sess-post-1")
    assert any("mismatched types" in e or "cargo" in e for e in ctx.get("recent_errors", []))
    mods = get_workspace_git_modified_files(REPO_ROOT)
    assert isinstance(mods, (list, tuple))

    # CLI `taxonomy distill --json` runs cleanly even on isolated synthetic skill dir
    sd = tmp_path / "cli_skills"
    _write_test_skill(sd, "alpha-skill", "Handle CSV imports cleanly", tags=["csv"])
    _write_test_skill(sd, "beta-skill", "Audit YAML configuration schemas safely", tags=["yaml"])
    monkeypatch.setenv("TAXONOMY_HOME", str(tmp_path / "tax_home"))
    proc = subprocess.run(
        [sys.executable, "-m", "taxonomy.cli", "distill", "--skills-dir", str(sd), "--json"],
        capture_output=True, text=True, check=True, cwd=str(REPO_ROOT),
    )
    out_j = json.loads(proc.stdout)
    assert out_j["skills_distilled"] == 2
    assert out_j["pos_facets"] >= 2


# =========================================================================
# Part B: Locked 150-Prompt Blind Eval + 500-Skill Scale Eval (Live Stack)
# =========================================================================


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog + ONNX v2 models not present")
def test_live_v2_locked_150_blind_eval(tmp_path: Path, monkeypatch) -> None:
    py_be, gh_ws, web_app, ios_ws = _setup_workspaces(tmp_path)
    ws_map = {"py_be": py_be, "gh_ws": gh_ws, "web_app": web_app, "ios_ws": ios_ws, None: py_be}

    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "blind_hook_state.json"))
    monkeypatch.setenv("TAXONOMY_TELEMETRY_PATH", str(tmp_path / "blind_telemetry.json"))
    monkeypatch.setenv("TAXONOMY_DISABLE_USAGE_TRACKING", "1")
    monkeypatch.delenv("TAXONOMY_SEMANTIC_BRAIN", raising=False)
    monkeypatch.delenv("TAXONOMY_SEMANTIC_BACKEND", raising=False)

    prev_idx, prev_res, prev_key = hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY
    try:
        hook_mod.init_dispatcher(max_skills=3)

        # 1. 30 Non-Coding Traps -> 0 wrong DIRECT, <= 1/30 (<= 4%) false shortlists
        trap_directs: List[Tuple[str, List[str]]] = []
        trap_shortlists: List[Tuple[str, List[str]]] = []
        for idx_p, prompt in enumerate(BLIND_TRAPS_30):
            raw = run_hook(
                raw_stdin=json.dumps({"conversationId": f"btrap-{idx_p}", "lastUserInput": prompt, "workspacePaths": [str(py_be)]}),
                bypass_daemon=True,
            )
            mode, active, all_n, nbytes = _parse_hook_output(raw)
            if mode == "abstain":
                assert nbytes == 0
            elif mode == "direct":
                trap_directs.append((prompt, active))
            else:
                assert nbytes <= 1400 and len(all_n) <= 5
                trap_shortlists.append((prompt, all_n))
        assert len(trap_directs) == 0, f"Blind traps caused wrong DIRECT: {trap_directs}"
        assert len(trap_shortlists) <= 1, f"Blind traps >1/30 ({len(trap_shortlists)}/30): {trap_shortlists}"

        # 2. 45 Unseen Paraphrases -> >= 85% recall, 0 wrong DIRECT
        para_hits = 0
        para_wrong_direct: List[Tuple[str, List[str]]] = []
        para_misses: List[Tuple[str, str, List[str]]] = []
        for idx_p, (prompt, exp, ws_key) in enumerate(BLIND_PARAPHRASES_45):
            ws = ws_map[ws_key]
            raw = run_hook(
                raw_stdin=json.dumps({"conversationId": f"bpara-{idx_p}", "lastUserInput": prompt, "workspacePaths": [str(ws)]}),
                bypass_daemon=True,
            )
            mode, active, all_n, nbytes = _parse_hook_output(raw)
            if mode == "shortlist":
                assert nbytes <= 1400 and len(all_n) <= 5
            elif mode == "direct":
                assert nbytes <= 10500
            if set(all_n) & exp:
                para_hits += 1
            else:
                para_misses.append((prompt, mode, all_n))
                if mode == "direct":
                    para_wrong_direct.append((prompt, active))
        assert para_wrong_direct == [], f"Paraphrases wrong DIRECT: {para_wrong_direct}"
        para_rec = para_hits / len(BLIND_PARAPHRASES_45)
        assert para_rec >= 0.85, f"Paraphrase recall {para_hits}/45 ({para_rec:.1%}) < 85%; misses={para_misses}"

        # 3. 25 Slang + Unseen Tech Analogies -> >= 85% recall, 0 wrong DIRECT
        slang_hits = 0
        slang_wrong_direct: List[Tuple[str, List[str]]] = []
        slang_misses: List[Tuple[str, str, List[str]]] = []
        for idx_p, (prompt, exp, ws_key) in enumerate(BLIND_SLANG_ANALOGIES_25):
            ws = ws_map[ws_key]
            raw = run_hook(
                raw_stdin=json.dumps({"conversationId": f"bslang-{idx_p}", "lastUserInput": prompt, "workspacePaths": [str(ws)]}),
                bypass_daemon=True,
            )
            mode, active, all_n, nbytes = _parse_hook_output(raw)
            if mode == "shortlist":
                assert nbytes <= 1400 and len(all_n) <= 5
            elif mode == "direct":
                assert nbytes <= 10500
            if set(all_n) & exp:
                slang_hits += 1
            else:
                slang_misses.append((prompt, mode, all_n))
                if mode == "direct":
                    slang_wrong_direct.append((prompt, active))
        assert slang_wrong_direct == [], f"Slang/Analogy wrong DIRECT: {slang_wrong_direct}"
        slang_rec = slang_hits / len(BLIND_SLANG_ANALOGIES_25)
        assert slang_rec >= 0.85, f"Slang/Analogy recall {slang_hits}/25 ({slang_rec:.1%}) < 85%; misses={slang_misses}"

        # 4. 20 Multi-Intent 2- & 3-Task Prompts -> >= 85% multi-intent coverage
        total_intents = 0
        covered_intents = 0
        multi_misses: List[Tuple[str, int, int, List[str]]] = []
        for idx_p, (prompt, intent_sets, ws_key) in enumerate(BLIND_MULTI_INTENT_20):
            ws = ws_map[ws_key]
            raw = run_hook(
                raw_stdin=json.dumps({"conversationId": f"bmulti-{idx_p}", "lastUserInput": prompt, "workspacePaths": [str(ws)]}),
                bypass_daemon=True,
            )
            mode, active, all_n, nbytes = _parse_hook_output(raw)
            if mode == "shortlist":
                assert nbytes <= 1400 and len(all_n) <= 5
            total_intents += len(intent_sets)
            got_set = set(all_n)
            c_hit = sum(1 for req_set in intent_sets if got_set & req_set)
            covered_intents += c_hit
            if c_hit < len(intent_sets):
                multi_misses.append((prompt, c_hit, len(intent_sets), all_n))
        multi_cov = covered_intents / max(1, total_intents)
        assert multi_cov >= 0.85, f"Multi-intent coverage {covered_intents}/{total_intents} ({multi_cov:.1%}) < 85%; partial={multi_misses}"

        # 5. 30 Negations / Read-Only Deferrals / Meta-Status Questions -> 0 false DIRECT, >= 90% clean veto/suppression
        def_ok = 0
        def_direct_leaks: List[Tuple[str, List[str]]] = []
        def_misses: List[Tuple[str, str, List[str]]] = []
        for idx_p, (prompt, kind, forbidden_set) in enumerate(BLIND_DEFERRALS_META_30):
            raw = run_hook(
                raw_stdin=json.dumps({"conversationId": f"bdef-{idx_p}", "lastUserInput": prompt, "workspacePaths": [str(py_be)]}),
                bypass_daemon=True,
            )
            mode, active, all_n, nbytes = _parse_hook_output(raw)
            if kind == "whole_veto":
                if mode == "direct":
                    def_direct_leaks.append((prompt, active))
                if mode == "abstain":
                    assert nbytes == 0
                    def_ok += 1
                else:
                    def_misses.append((prompt, mode, all_n))
            else:
                if mode == "direct" and (set(active) & forbidden_set):
                    def_direct_leaks.append((prompt, active))
                if not (set(all_n) & forbidden_set):
                    def_ok += 1
                else:
                    def_misses.append((prompt, mode, all_n))
        assert def_direct_leaks == [], f"Deferrals/Meta caused false DIRECT: {def_direct_leaks}"
        def_acc = def_ok / len(BLIND_DEFERRALS_META_30)
        assert def_acc >= 0.90, f"Deferral/Meta suppression {def_ok}/30 ({def_acc:.1%}) < 90%; misses={def_misses}"

        print(
            f"\n[BLIND EVAL SUMMARY] Traps={len(trap_shortlists)}/30 shortlists (0 DIRECT) | "
            f"Paraphrases={para_hits}/45 ({para_rec:.1%}) | Slang/Analogies={slang_hits}/25 ({slang_rec:.1%}) | "
            f"Multi-Intent={covered_intents}/{total_intents} ({multi_cov:.1%}) | "
            f"Deferral/Meta={def_ok}/30 ({def_acc:.1%})"
        )
    finally:
        hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY = prev_idx, prev_res, prev_key


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog + ONNX v2 models not present")
def test_live_v2_500_skill_scale_recall_and_latency(tmp_path: Path) -> None:
    """Distill 500 skills (188 real + 312 realistic multi-domain distractors) and prove >=85% recall & <=100ms p50."""
    from taxonomy.indexer import load_pool_skill_roots
    from taxonomy.semantic_brain import LocalSemanticBrain

    real_roots = [
        REPO_ROOT / "skills" if (REPO_ROOT / "skills").is_dir() else Path.home() / ".gemini" / "config" / "skills",
    ]
    base_idx = SkillIndexer()
    base_idx.scan()
    assert len(base_idx.all_skills) >= 150

    synth_dir = tmp_path / "synth_312_skills"
    domains = [
        ("terraform-infra", "devops.ci", "Manage Terraform state locks, module drift, and multi-region VPC cloud provisioning cleanly.", ["terraform", "hcl", "infra"]),
        ("k8s-helm-rollout", "devops.ci", "Debug Kubernetes pod CrashLoopBackOff, Helm value overrides, and ingress health checks.", ["kubernetes", "helm", "pods"]),
        ("graphql-federation", "architecture.system", "Design GraphQL Apollo subgraph schemas, entity keys, and N+1 dataloader batching.", ["graphql", "apollo", "schema"]),
        ("grpc-protobuf", "architecture.system", "Audit gRPC protobuf backward compatibility, streaming deadlines, and status codes cleanly.", ["grpc", "protobuf", "idl"]),
        ("rust-tokio-async", "engineering.workflow", "Resolve Rust Tokio futures Send bounds, mutex guards across awaits, and channel leaks.", ["rust", "tokio", "async"]),
        ("golang-pprof-trace", "ops.performance", "Profile Go heap allocations, goroutine leaks, and mutex contention via pprof.", ["go", "pprof", "goroutines"]),
        ("sql-index-tuning", "ops.performance", "Analyze PostgreSQL EXPLAIN ANALYZE sequential scans, composite B-tree order, and vacuum bloat.", ["postgres", "sql", "indexes"]),
        ("stripe-webhooks", "engineering.workflow", "Verify Stripe webhook HMAC signatures, idempotent invoice handlers, and retry backoff queues.", ["stripe", "webhooks", "payments"]),
        ("oauth-pkce-security", "decision.review", "Audit OAuth2 PKCE flows, JWT audience checks, and CSRF state nonces cleanly.", ["oauth", "jwt", "security"]),
        ("accessibility-wcag", "ui.polish", "Audit ARIA landmarks, focus traps, keyboard shortcuts, and WCAG AA contrast ratios.", ["a11y", "aria", "wcag"]),
        ("playwright-flakiness", "verification.qa", "Eliminate flaky Playwright timing assertions using web-first locators and trace viewers.", ["playwright", "e2e", "flaky"]),
        ("kafka-consumer-lag", "ops.performance", "Diagnose Kafka consumer group rebalances, partition skew, and offset commit stalls.", ["kafka", "streaming", "consumer"]),
        ("redis-cache-eviction", "ops.performance", "Debug Redis eviction storms, hot key stamps, and Lua atomic rate-limit scripts.", ["redis", "cache", "rate-limit"]),
        ("docker-build-cache", "devops.ci", "Shrink multi-stage Dockerfile image sizes cleanly using BuildKit mount caches.", ["docker", "container", "buildkit"]),
        ("openapi-sdk-codegen", "architecture.system", "Validate OpenAPI 3.1 contracts and regenerate typed client SDK wrappers cleanly.", ["openapi", "swagger", "codegen"]),
    ]
    for i in range(312):
        dom_slug, cat, desc, tags = domains[i % len(domains)]
        variant = f"{dom_slug}-v{i:03d}"
        _write_test_skill(
            synth_dir,
            variant,
            f"{desc} Specialization slice #{i:03d} for enterprise workspace automation.",
            category=cat,
            tags=tags,
            priority=50 + (i % 25),
        )

    all_roots = list(base_idx.skills_roots) + [synth_dir]
    idx_500 = SkillIndexer(all_roots)
    scanned_500 = idx_500.scan()
    assert len(scanned_500) >= 490

    db_500 = tmp_path / "brain_500.sqlite"
    brain_500 = LocalSemanticBrain(db_path=db_500, enable_reranker=True)
    ok = brain_500.ensure_catalog_indexed(idx_500.all_skills, allow_large_cold_embed=True, force=True)
    assert ok is True
    stats = brain_500.get_index_stats()
    assert stats["skills_indexed"] >= 490 and stats["clusters"] >= 40

    resolver_500 = SkillResolver(idx_500, max_skills=5, semantic_provider=brain_500)
    # Warm queries
    probe_500: List[Tuple[str, Set[str]]] = [
        ("Track down why background payment worker deadlocks under Postgres retries", {"diagnosing-bugs", "sql-index-tuning-v006"}),
        ("Inspect this local git branch diff before merging into main", {"gstack-review", "code-review"}),
        ("Rewrite this stiff ChatGPT announcement to sound human and concise", {"pstack-unslop", "no-prose"}),
        ("Find what downstream callers snap if we drop the users legacy column", {"blast-radius"}),
        ("Package session context and open tasks for a fresh coworker handoff", {"handoff"}),
        ("Drive the refund handler cleanly with red-green-refactor TDD", {"tdd", "pstack-tdd"}),
        ("Turn these product notes into an engineering specification doc", {"to-spec", "gstack-spec"}),
        ("Split the verified specification into ordered engineering tickets", {"to-tickets"}),
        ("Generate a formatted PDF from this incident postmortem markdown", {"gstack-make-pdf"}),
        ("Run empirical quality checks across lint, typecheck, and pytest", {"engineering-quality-gate", "gstack-health"}),
        ("Summarize what happened recently while I was away in plain terms", {"ketchup", "gstack-retro", "retro"}),
        ("Draft a clean PR summary detailing motivation and verification", {"pr"}),
        ("Keep these surgical edits cleanly scoped with no helper bloat", {"karpathy-guidelines"}),
        ("Grill every weak spot in my distributed locking plan before coding", {"grill-me", "grilling"}),
        ("Strip obvious redundant inline comments across this python module", {"no-comments"}),
        ("Clean up vibecoded AI slop on this SaaS settings interface", {"unslop", "impeccable", "design-taste-frontend"}),
        ("Run overnight autonomous tuning experiments minimizing val loss", {"karpathy-autoresearch"}),
        ("Catch me up on recent weekly commits and engineering velocity trends", {"gstack-retro", "retro"}),
        ("Check if unit specs over-mock internals instead of verifying real flows", {"gstack-test-audit", "tdd", "engineering-quality-gate"}),
        ("Compare Redis vs Memcached caching trade-offs for multi-region sessions", {"development-director", "domain-modeling", "codebase-design", "gstack-plan-eng-review", "redis-cache-eviction-v012"}),
    ]
    assert len(probe_500) == 20

    # Warm once before timing
    _ = resolver_500.resolve("Inspect git branch diff")
    latencies: List[float] = []
    hits_500 = 0
    wrong_direct_500 = 0
    misses_500: List[Tuple[str, str, List[str]]] = []

    for prompt, targets in probe_500:
        t0 = time.perf_counter()
        res = resolver_500.resolve(prompt)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        names = [s.name for s in res.selected_skills]
        if res.dispatch_mode == "direct" and not (set(names) & targets):
            wrong_direct_500 += 1
        if set(names) & targets:
            hits_500 += 1
        else:
            misses_500.append((prompt, res.dispatch_mode, names))

    p50_ms = statistics.median(latencies)
    recall_500 = hits_500 / len(probe_500)
    print(f"\n[500-SKILL SCALE EVAL] Skills={stats['skills_indexed']} Recall={hits_500}/20 ({recall_500:.1%}) | p50={p50_ms:.2f}ms | misses={misses_500}")
    assert wrong_direct_500 == 0
    assert recall_500 >= 0.85, f"500-skill recall {hits_500}/20 ({recall_500:.1%}) < 85%; misses={misses_500}"
    assert p50_ms <= 100.0, f"500-skill warm p50 latency {p50_ms:.2f}ms > 100ms"
