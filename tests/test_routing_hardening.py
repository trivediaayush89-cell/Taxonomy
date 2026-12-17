"""TDD regression and hardening suite for stricter direct gating, opt-in niche skills, and pool gate triggers."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from taxonomy.adapters import get_adapter
from taxonomy.antigravity_hook import run_hook
from taxonomy.gate import CompoundGate
import taxonomy.hook as hook_mod
from taxonomy.indexer import SkillIndexer
from taxonomy.registry import register_opt_in_skill, reset_opt_in_registry
from taxonomy.resolver import SkillResolver
from taxonomy.taste import TasteProfile


def _write_skill(
    root: Path,
    folder: str,
    name: str,
    desc: str,
    category: str = "engineering.workflow",
    tags: list[str] | None = None,
    priority: int = 75,
    provenance: str = "test",
) -> None:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    tag_str = ", ".join(tags or [name])
    (d / "SKILL.md").write_text(
        f"---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        f"category: {category}\n"
        f"tags: [{tag_str}]\n"
        f"status: active\n"
        f"priority: {priority}\n"
        f"provenance: {provenance}\n"
        f"---\n\nRun focused verification steps.\n",
        encoding="utf-8",
    )


def _create_sample_workspaces(base: Path) -> tuple[Path, Path, Path]:
    py_be = base / "py_be"
    py_be.mkdir()
    (py_be / "pyproject.toml").write_text(
        "[project]\nname='api'\ndependencies=['fastapi','pytest','sqlalchemy']\n",
        encoding="utf-8",
    )
    py_ci = base / "py_ci"
    py_ci.mkdir()
    (py_ci / "pyproject.toml").write_text("[project]\nname='api'\n", encoding="utf-8")
    (py_ci / ".github" / "workflows").mkdir(parents=True)
    (py_ci / ".github" / "workflows" / "ci.yml").write_text("on: [push]\n", encoding="utf-8")

    web_app = base / "web_app"
    web_app.mkdir()
    (web_app / "package.json").write_text(
        json.dumps({"dependencies": {"next": "14.2.0", "react": "18.3.0", "tailwindcss": "3.4.0"}}),
        encoding="utf-8",
    )
    return py_be, py_ci, web_app


def test_large_catalog_direct_gating_requires_strong_floor_and_margin(tmp_path: Path) -> None:
    """Fix 1: At N > 27, moderate (9..17.9) or tight-margin (< 0.35) non-slash hits downgrade to ~280-tok shortlist."""
    skills_dir = tmp_path / "skills"

    _write_skill(
        skills_dir,
        "canary-watcher",
        "canary-watcher",
        "Monitor canary traffic health after deploy rollouts.",
        category="verification.qa",
        tags=["canary", "monitoring"],
        priority=78,
    )
    _write_skill(
        skills_dir,
        "diff-inspector-a",
        "diff-inspector-a",
        "Inspect branch diff regressions, null checks, and migration safety before merging.",
        category="decision.review",
        tags=["diff", "branch", "migration", "regressions"],
        priority=80,
    )
    _write_skill(
        skills_dir,
        "diff-inspector-b",
        "diff-inspector-b",
        "Inspect branch diff regressions, null checks, and migration safety along standards.",
        category="decision.review",
        tags=["diff", "branch", "migration", "regressions"],
        priority=75,
    )
    _write_skill(
        skills_dir,
        "autoresearch-loop",
        "autoresearch-loop",
        "Autonomous overnight experiment hill-climbing with program-md and results-tsv.",
        category="research.experiment",
        tags=["autoresearch", "experiment-loop", "overnight", "hillclimb", "results-tsv"],
        priority=82,
    )
    for i in range(26):
        _write_skill(
            skills_dir,
            f"util-{i:02d}",
            f"util-{i:02d}",
            f"General helper utility {i} for workspace maintenance.",
            tags=[f"util{i}"],
        )

    idx = SkillIndexer([skills_dir])
    skills = idx.scan()
    assert len(skills) == 30

    resolver = SkillResolver(idx, max_skills=3, taste_profile=TasteProfile(), enable_efficacy_bias=False, enable_triad=False)
    adapter = get_adapter("antigravity-hook")

    # 1. Moderate uncontested hit (score in 4..17.9) -> shortlist with compact <=1400B payload
    res_mod = resolver.resolve("Add a canary flag to our database table", force_route=True)
    top_mod = max(sc.final_score for sc in res_mod.skill_scores.values())
    assert 4.0 <= top_mod < 18.0
    assert res_mod.dispatch_mode == "shortlist"
    shortlist_msg = adapter.build_payload(res_mod, "canary").additional_context
    assert "<taxonomy-shortlist" in shortlist_msg
    assert len(shortlist_msg.encode("utf-8")) <= 1400

    # 2. High score >= 18.0 but tight margin (< 0.35) -> shortlist
    res_tie = resolver.resolve("Review branch diff regressions and migration safety before merging")
    top_tie = max(sc.final_score for sc in res_tie.skill_scores.values())
    assert top_tie >= 18.0
    assert res_tie.relative_margin < 0.35
    assert res_tie.dispatch_mode == "shortlist"

    # 3. Clear winner (>= 18.0 AND rel_margin >= 0.35) -> direct
    res_direct = resolver.resolve(
        "Run autoresearch-loop for an overnight hillclimb experiment loop with results-tsv"
    )
    top_direct = max(sc.final_score for sc in res_direct.skill_scores.values())
    assert top_direct >= 18.0
    assert res_direct.relative_margin >= 0.35
    assert res_direct.dispatch_mode == "direct"
    assert res_direct.confidence == "high"

    # 4. Explicit /slash or prefer -> always direct even below 18.0 (including direct SkillResolver call without prefer=)
    res_slash_direct = resolver.resolve("/canary-watcher check canary", force_route=True)
    assert res_slash_direct.dispatch_mode == "direct"
    assert res_slash_direct.selected_skills[0].name == "canary-watcher"


def test_niche_utilities_and_micro_principles_require_opt_in(tmp_path: Path) -> None:
    """Fix 2: Hyper-niche utilities and principle-* rules stay isolated unless explicitly invoked."""
    skills_dir = tmp_path / "skills"
    _write_skill(
        skills_dir,
        "gstack-freeze",
        "gstack-freeze",
        "Restrict file edits and changes to a directory boundary.",
        tags=["freeze", "edits", "changes", "boundary"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "gstack-unfreeze",
        "gstack-unfreeze",
        "Clear edit restrictions and remove freeze boundaries.",
        tags=["unfreeze", "edit", "remove", "clear"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "gstack-setup-browser-cookies",
        "gstack-setup-browser-cookies",
        "Import Chromium cookies for authenticated browser testing.",
        tags=["import", "cookies", "auth", "browser"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "gstack-skillify",
        "gstack-skillify",
        "Codify a repeatable browser scrape flow into a script skill.",
        tags=["scrape", "skill", "python", "script"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "gstack-write-skill",
        "gstack-write-skill",
        "Write and trim agent skills without bloat.",
        tags=["write", "skill", "edit"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "principle-test-behavior-not-implementation",
        "principle-test-behavior-not-implementation",
        "Assert behavior in unit tests instead of private service internals.",
        category="engineering.principle",
        tags=["unit-tests", "testing", "service", "behavior"],
        priority=45,
        provenance="pstack",
    )
    _write_skill(
        skills_dir,
        "collided-principle",
        "pstack:principle-custom-rule",
        "Collision-prefixed rule for test behavior.",
        category="general",
        tags=["unit-tests", "behavior"],
        priority=45,
        provenance="pstack",
    )
    _write_skill(
        skills_dir,
        "pr",
        "pr",
        "Write a concise pull request description for recent changes.",
        tags=["pr", "pull-request", "changes"],
        priority=76,
        provenance="mstack",
    )
    _write_skill(
        skills_dir,
        "tdd",
        "tdd",
        "Test-driven development workflow for writing unit tests and features.",
        category="verification.qa",
        tags=["tdd", "unit-tests", "testing"],
        priority=78,
        provenance="mstack",
    )
    _write_skill(
        skills_dir,
        "no-prose",
        "no-prose",
        "Remove verbose filler and AI slop prose when editing blog writing.",
        category="writing.prose",
        tags=["prose", "edit", "writing", "blog", "slop"],
        priority=70,
        provenance="pstack",
    )
    _write_skill(
        skills_dir,
        "custom-niche-helper",
        "custom-niche-helper",
        "Special clean helper for refactor tasks.",
        tags=["clean", "refactor", "helper"],
        priority=75,
    )

    idx = SkillIndexer([skills_dir])
    idx.scan()
    resolver = SkillResolver(idx, max_skills=3, taste_profile=TasteProfile(), enable_efficacy_bias=False, enable_triad=False)

    # 1. Generic prompts and ambiguous prose must NOT unlock opt-in utilities or collided principles
    assert "gstack-setup-browser-cookies" not in resolver.resolve("Clean up the unused imports in auth.py", force_route=True).skill_scores
    r_pr = resolver.resolve("Write a PR description for these changes")
    assert "gstack-freeze" not in r_pr.skill_scores and any(s.name == "pr" for s in r_pr.selected_skills)

    r_blog = resolver.resolve("Help me edit this blog post to remove AI slop prose")
    assert "gstack-unfreeze" not in r_blog.skill_scores and "gstack-write-skill" not in r_blog.skill_scores
    assert any(s.name == "no-prose" for s in r_blog.selected_skills)

    r_tests = resolver.resolve("Write unit tests for this service")
    assert "principle-test-behavior-not-implementation" not in r_tests.skill_scores
    assert "pstack:principle-custom-rule" not in r_tests.skill_scores
    assert any(s.name == "tdd" for s in r_tests.selected_skills)

    assert "gstack-skillify" not in resolver.resolve("Write a Python script to scrape a CSV").skill_scores
    assert "gstack-write-skill" not in resolver.resolve("Help me write skill tests for this module", force_route=True).skill_scores
    assert "gstack-freeze" not in resolver.resolve("Please unfreeze edits in this folder", force_route=True).skill_scores

    # 2. Explicit slash (quoted/backticked/mid-prompt), exact skill name, or explicit pstack principle unlocks opt-in
    assert any(s.name == "gstack-freeze" for s in resolver.resolve("Use `/freeze` on src/", force_route=True).selected_skills)
    assert any(s.name == "gstack-unfreeze" for s in resolver.resolve("Run /unfreeze across the repo", force_route=True).selected_skills)
    assert any(s.name == "gstack-write-skill" for s in resolver.resolve("Use /write-skill to draft it", force_route=True).selected_skills)
    assert any(s.name == "gstack-setup-browser-cookies" for s in resolver.resolve("Please setup browser cookies from Chromium", force_route=True).selected_skills)
    assert any(s.name == "principle-test-behavior-not-implementation" for s in resolver.resolve("Apply poteto principle for unit tests", force_route=True).selected_skills)
    assert any(s.name == "gstack-skillify" for s in resolver.resolve("Run gstack-skillify on my last session", force_route=True).selected_skills)

    # 3. Dynamic registry add & reset
    try:
        register_opt_in_skill("custom-niche-helper")
        assert "custom-niche-helper" not in resolver.resolve("Refactor and clean this helper code", force_route=True).skill_scores
    finally:
        reset_opt_in_registry()

    assert any(s.name == "custom-niche-helper" for s in resolver.resolve("Refactor and clean this helper code", force_route=True).selected_skills)


def test_compound_gate_pool_triggers_without_false_positives() -> None:
    """Fix 3: Natural-language pool triggers route cleanly while keeping all benchmark & casual negatives bypassed."""
    gate = CompoundGate(enable_semantic_fallback=True)

    must_route = [
        "Can you check why the login button isn't working on localhost:3000?",
        "Create a PDF report of the quarterly metrics",
        "make this a pdf",
        "export to pdf",
        "Update our docs after shipping this release",
        "Give me a weekly summary of what our team shipped",
        "Help me design this feature before I start coding",
        "Check security before I write code for payments",
        "Summarize this chat so another agent can continue",
        "let's hand off to another agent",
        "compact this chat so I can continue in a fresh session",
        "/freeze src/",
    ]
    for prompt in must_route:
        res = gate.evaluate(prompt, record_telemetry=False)
        assert res.should_route is True, f"Expected CompoundGate to route: {prompt!r} (got {res.reason})"
        assert res.tier >= 2

    must_bypass = [
        "Has my Amazon package shipped yet?",
        "What is your favorite feature in classic literature?",
        "Help me design a simple sandwich for a road trip",
        "plan a feature film about space",
        "design a feature wall for my living room",
        "Goodbye, talk to you later!",
        "/etc/hosts check config",
    ]
    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    for fname in ("labeled_routing_dataset.json", "near_duplicate_dataset.json"):
        ds = json.loads((benchmarks_dir / fname).read_text(encoding="utf-8"))
        must_bypass.extend(row["prompt"] for row in ds if not row.get("expected_gate", True))

    for prompt in must_bypass:
        res = gate.evaluate(prompt, record_telemetry=False)
        assert res.should_route is False, f"False trigger on negative prompt: {prompt!r} ({res.reason})"


def test_live_adversarial_traps_and_pool_triggers(tmp_path: Path, monkeypatch) -> None:
    """Slice 4: Live 188-skill catalog resists false DIRECT misfires, suppresses niche rules, and routes pool triggers."""
    pool_dir = Path.home() / ".gemini" / "taxonomy" / "pool"
    if not (pool_dir / "gstack" / "skills").is_dir() or not (pool_dir / "pstack" / "skills").is_dir():
        pytest.skip("Live 2-tier stack pool not installed on this runner")

    py_be, py_ci, web_app = _create_sample_workspaces(tmp_path)
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "hook_state.json"))
    prev_idx, prev_res, prev_key = hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY

    try:
        hook_mod.init_dispatcher(max_skills=3)

        def _call_hook(conv_id: str, prompt: str, ws: Path | None) -> str:
            payload = {
                "conversationId": conv_id,
                "lastUserInput": prompt,
                "workspacePaths": [str(ws)] if ws else [],
            }
            out = json.loads(run_hook(raw_stdin=json.dumps(payload)))
            assert "injectSteps" in out and out["injectSteps"], f"Expected hook injection for {prompt!r}"
            return out["injectSteps"][0]["systemMessage"]["systemMessage"]

        msg_imports = _call_hook("adv-1", "Clean up the unused imports in auth.py", py_be)
        assert "<taxonomy-shortlist" in msg_imports
        assert "gstack-setup-browser-cookies" not in msg_imports
        assert "gstack-ios" not in msg_imports

        assert "<taxonomy-shortlist" in _call_hook("adv-2", "Add a canary flag to our feature flags database table", py_be)

        msg_csv = _call_hook("adv-3", "Write a Python script to scrape a CSV and plot it", py_be)
        assert "<taxonomy-shortlist" in msg_csv
        assert "gstack-skillify" not in msg_csv

        msg_pr = _call_hook("adv-4", "Write a PR description for these changes", py_be)
        assert '<taxonomy-dispatch' in msg_pr and 'mode="direct">' in msg_pr and "pr" in msg_pr
        assert "gstack-freeze" not in msg_pr

        msg_blog = _call_hook("adv-5", "Help me edit this blog post to remove AI slop prose", None)
        assert "gstack-unfreeze" not in msg_blog and "`unslop`" not in msg_blog
        assert "pstack-unslop" in msg_blog and "no-prose" in msg_blog

        msg_tests = _call_hook("adv-6", "Write unit tests for this service", py_be)
        assert "<taxonomy-shortlist" in msg_tests and "principle-" not in msg_tests and "tdd" in msg_tests

        assert "gstack-document-release" in _call_hook("pool-1", "Update our docs after shipping this release", py_ci)
        assert "gstack-make-pdf" in _call_hook("pool-2", "Create a PDF report of the quarterly metrics", py_be)
        assert "gstack-retro" in _call_hook("pool-3", "Give me a weekly summary of what our team shipped", py_be)
        assert "handoff" in _call_hook("pool-4", "Summarize this chat so another agent can continue", py_be)
        assert "<taxonomy-shortlist" in _call_hook("pool-5", "Help me design this feature before I start coding", py_be)

        msg_localhost = _call_hook("pool-6", "Can you check why the login button isn't working on localhost:3000?", web_app)
        assert "<taxonomy-shortlist" in msg_localhost and "gstack-setup-browser-cookies" not in msg_localhost

        # Explicit mid-prompt slash invocation for opt-in freeze works cleanly via hook without pulling gstack-freeze into casual prose
        msg_mid_slash = _call_hook("adv-7", "Use `/freeze` on src/ while I refactor", py_be)
        assert '<taxonomy-dispatch' in msg_mid_slash and 'gstack-freeze' in msg_mid_slash
    finally:
        hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY = prev_idx, prev_res, prev_key


def test_non_sentry_qa_skill_does_not_starve_protected_qa_sentry(tmp_path: Path) -> None:
    """Pass 2 still recruits a missing protected QA sentry even when a non-sentry verification.qa skill wins Pass 1."""
    skills_dir = tmp_path / "skills"
    _write_skill(
        skills_dir,
        "research",
        "research",
        "Explore FastAPI and PostgreSQL REST API codebases before editing.",
        category="research.exploration",
        tags=["research", "fastapi", "postgresql", "rest", "api"],
        priority=90,
    )
    _write_skill(
        skills_dir,
        "prototype",
        "prototype",
        "Build FastAPI and PostgreSQL REST API prototypes cleanly.",
        category="engineering.workflow",
        tags=["prototype", "fastapi", "postgresql", "api"],
        priority=88,
    )
    _write_skill(
        skills_dir,
        "gstack-qa",
        "gstack-qa",
        "QA verification checklist for FastAPI endpoints and services.",
        category="verification.qa",
        tags=["qa", "verification", "fastapi"],
        priority=86,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "extra-qa-helper",
        "extra-qa-helper",
        "Secondary snapshot helper for browser visual verification.",
        category="verification.qa",
        tags=["snapshot", "visual-diff"],
        priority=95,
    )
    _write_skill(
        skills_dir,
        "development-director",
        "development-director",
        "System architecture and cross-module planning lead.",
        category="orchestration.lead",
        tags=["architecture", "orchestration"],
        priority=85,
    )
    _write_skill(
        skills_dir,
        "engineering-quality-gate",
        "engineering-quality-gate",
        "Protected final quality gate for build, test, and security verification.",
        category="verification.qa",
        tags=["quality-gate", "verification"],
        priority=80,
    )
    for i in range(75):
        _write_skill(
            skills_dir,
            f"pad-util-{i:02d}",
            f"pad-util-{i:02d}",
            f"Unrelated padding utility {i}.",
            tags=[f"padutil{i}"],
            priority=40,
        )

    idx = SkillIndexer([skills_dir])
    assert len(idx.scan()) == 81
    resolver = SkillResolver(
        idx,
        max_skills=5,
        taste_profile=TasteProfile(),
        enable_efficacy_bias=False,
        enable_triad=True,
    )
    prompt = "Create a high-performance REST API with FastAPI, PostgreSQL, and qa verification"

    res = resolver.resolve(prompt)
    selected_names = [s.name for s in res.selected_skills]
    assert "gstack-qa" in selected_names
    assert "development-director" in selected_names
    assert "engineering-quality-gate" in selected_names
    assert "extra-qa-helper" not in selected_names

    res_override = resolver.resolve(prompt, allow_sentry_override=True)
    override_names = [s.name for s in res_override.selected_skills]
    assert "gstack-qa" in override_names
    assert "development-director" in override_names
    assert "extra-qa-helper" not in override_names
    assert "engineering-quality-gate" not in override_names

