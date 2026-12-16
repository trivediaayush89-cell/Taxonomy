"""Unit tests and 25-prompt golden eval for 2-tier stack routing, confidence modes, and repo-aware filtering."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import pytest

from taxonomy.adapters import AntigravityHookAdapter, get_adapter
from taxonomy.antigravity_hook import run_hook
from taxonomy.fingerprint import clear_fingerprint_cache, detect_project_fingerprint
import taxonomy.hook as hook_mod
from taxonomy.indexer import SkillIndexer, load_pool_skill_roots
from taxonomy.registry import get_default_taste_path
from taxonomy.resolver import SkillResolver
from taxonomy.taste import TasteProfile, clear_taste_cache, load_taste_file


@pytest.fixture(autouse=True)
def _clean_taxonomy_caches():
    clear_fingerprint_cache()
    clear_taste_cache()
    yield
    clear_fingerprint_cache()
    clear_taste_cache()


def _write_skill(
    root: Path,
    folder: str,
    name: str,
    desc: str,
    category: str = "engineering.workflow",
    tags: list[str] | None = None,
    priority: int = 75,
    provenance: str = "test",
    body: str = "Run focused steps carefully.\n",
) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    skill_md = d / "SKILL.md"
    tag_str = ", ".join(tags or [name])
    skill_md.write_text(
        f"---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        f"category: {category}\n"
        f"tags: [{tag_str}]\n"
        f"status: active\n"
        f"priority: {priority}\n"
        f"provenance: {provenance}\n"
        f"---\n\n{body}",
        encoding="utf-8",
    )
    return skill_md


# =========================================================================
# Hermetic Unit Tests (run anywhere, including CI)
# =========================================================================


def test_pool_discovery_and_collision_disambiguation(tmp_path: Path, monkeypatch) -> None:
    plugins_dir = tmp_path / "plugins"
    pool_dir = tmp_path / "pool"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")

    # Core plugin with compact skill
    _write_skill(plugins_dir / "core" / "skills", "tdd", "tdd", "Core TDD loop", provenance="mstack")
    (plugins_dir / "core" / "plugin.json").write_text('{"name": "core"}\n', encoding="utf-8")

    # Pool pack with distinct skill + colliding skill
    _write_skill(pool_dir / "ext" / "skills", "gstack-ship", "gstack-ship", "Ship release PR", provenance="gstack")
    _write_skill(pool_dir / "ext" / "skills", "tdd", "tdd", "Pool alternate TDD", provenance="pstack")
    (pool_dir / "ext" / "pool.json").write_text('{"name": "ext"}\n', encoding="utf-8")

    # Disabled pool pack
    _write_skill(pool_dir / "muted" / "skills", "muted-skill", "muted-skill", "Should stay excluded")
    (pool_dir / "muted" / "pool.json").write_text('{"name": "muted", "disabled": true}\n', encoding="utf-8")

    assert [n for n, _ in load_pool_skill_roots(pool_dir)] == ["ext"]

    monkeypatch.setattr("taxonomy.indexer.DEFAULT_SKILL_ROOTS", [tmp_path / "g", tmp_path / "a", tmp_path / "b"])
    monkeypatch.setattr("taxonomy.indexer.DEFAULT_SKILLS_CONFIG_PATH", tmp_path / "missing_skills.json")

    idx = SkillIndexer(plugins_dir=plugins_dir, config_json_path=cfg_path, pool_dir=pool_dir)
    skills = idx.scan()

    assert "tdd" in skills
    assert "gstack-ship" in skills
    assert "ext:tdd" in skills
    assert "muted-skill" not in skills
    assert skills["tdd"].description == "Core TDD loop"
    assert skills["ext:tdd"].description == "Pool alternate TDD"


def test_fingerprint_ios_and_github_workflows_detection_and_invalidation(tmp_path: Path) -> None:
    # 1. Pure Python repo initially has neither iOS nor GitHub Actions
    py_repo = tmp_path / "py_service"
    py_repo.mkdir()
    (py_repo / ".git").mkdir()
    (py_repo / "pyproject.toml").write_text("[project]\nname = 'api'\ndependencies = ['fastapi']\n", encoding="utf-8")

    fp1 = detect_project_fingerprint(py_repo)
    assert fp1.is_pure_backend is True
    assert fp1.has_ios is False
    assert fp1.has_github_workflows is False

    # Add GitHub Actions workflow in-place -> cache must invalidate
    time.sleep(0.02)
    wf_dir = py_repo / ".github" / "workflows"
    wf_dir.mkdir(parents=True)
    (wf_dir / "ci.yml").write_text("name: CI\non: [push]\n", encoding="utf-8")

    fp2 = detect_project_fingerprint(py_repo)
    assert fp2 is not fp1
    assert fp2.has_github_workflows is True
    assert "github-actions" in fp2.detected_ecosystems
    assert ".github/workflows/ci.yml" in fp2.manifest_files

    # 2. SwiftPM / Xcode iOS project sets has_ios=True and is_pure_backend=False
    ios_repo = tmp_path / "ios_client"
    ios_repo.mkdir()
    (ios_repo / ".git").mkdir()
    (ios_repo / "Package.swift").write_text("// swift-tools-version:5.9\n", encoding="utf-8")
    src_sub = ios_repo / "Sources" / "App"
    src_sub.mkdir(parents=True)
    (src_sub / "ContentView.swift").write_text("import SwiftUI\n", encoding="utf-8")
    (ios_repo / "Client.xcodeproj").mkdir()

    fp_ios = detect_project_fingerprint(ios_repo)
    assert fp_ios.has_ios is True
    assert "ios" in fp_ios.detected_ecosystems
    assert "swift" in fp_ios.detected_ecosystems
    assert fp_ios.is_pure_backend is False


def test_repo_aware_filtering_ios_ci_and_backend_ui_isolation(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    _write_skill(
        skills_dir,
        "gstack-ios-fix",
        "gstack-ios-fix",
        "Autonomous iOS Swift bug fixer on Simulator or iPhone.",
        category="mobile.ios",
        tags=["ios", "swift", "iphone", "xcode", "bug"],
        priority=75,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "gstack-ci-audit",
        "gstack-ci-audit",
        "Audit GitHub Actions CI workflows, cache hit rates, and runner spend.",
        category="decision.review",
        tags=["ci", "github-actions", "workflows", "audit"],
        priority=76,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "ui-table-styler",
        "ui-table-styler",
        "Polish table and settings UI layouts in CSS and components.",
        category="ui.product",
        tags=["ui", "table", "settings", "polish"],
        priority=75,
    )
    _write_skill(
        skills_dir,
        "diagnosing-bugs",
        "diagnosing-bugs",
        "Systematic root-cause diagnosis loop for backend and app bugs.",
        category="engineering.workflow",
        tags=["debug", "bug", "regression", "diagnose"],
        priority=76,
        provenance="mstack",
    )
    _write_skill(
        skills_dir,
        "development-director",
        "development-director",
        "Systems architect and engineering workflow coordinator.",
        category="orchestration.lead",
        tags=["architecture", "python", "sql", "backend"],
        priority=80,
    )
    _write_skill(
        skills_dir,
        "engineering-quality-gate",
        "engineering-quality-gate",
        "Empirical quality verification gate running tests and linters.",
        category="verification.qa",
        tags=["qa", "testing", "pytest"],
        priority=80,
    )

    # Pure Python backend repo (no iOS, no .github/workflows, no frontend)
    py_repo = tmp_path / "py_repo"
    py_repo.mkdir()
    (py_repo / "pyproject.toml").write_text("[project]\nname='be'\ndependencies=['fastapi','pytest']\n", encoding="utf-8")

    # CI-enabled repo
    ci_repo = tmp_path / "ci_repo"
    ci_repo.mkdir()
    (ci_repo / "pyproject.toml").write_text("[project]\nname='ci'\n", encoding="utf-8")
    (ci_repo / ".github" / "workflows").mkdir(parents=True)
    (ci_repo / ".github" / "workflows" / "ci.yml").write_text("on: [push]\n", encoding="utf-8")

    # iOS repo
    ios_repo = tmp_path / "ios_repo"
    ios_repo.mkdir()
    (ios_repo / "MyApp.xcodeproj").mkdir()
    (ios_repo / "App.swift").write_text("import SwiftUI\n", encoding="utf-8")

    idx = SkillIndexer([skills_dir])
    idx.scan()

    # 1. Pure backend hides iOS skills, hides ci-audit without workflows, and hides UI on table/settings
    res_py = SkillResolver(idx, workspace_root=py_repo, taste_profile=TasteProfile(), enable_efficacy_bias=False)
    r_ios_in_py = res_py.resolve("Fix this iOS Swift bug on iPhone")
    assert all(s.name != "gstack-ios-fix" for s in r_ios_in_py.selected_skills)
    assert "gstack-ios-fix" not in r_ios_in_py.skill_scores

    r_ci_in_py = res_py.resolve("Audit GitHub Actions CI workflow speed", force_route=True)
    assert all(s.name != "gstack-ci-audit" for s in r_ci_in_py.selected_skills)

    r_ui_in_py = res_py.resolve("Polish the settings table exporter script in Python")
    assert all(not s.category.startswith(("ui.", "frontend.")) for s in r_ui_in_py.selected_skills)

    # Explicit user override still allows gstack-ios-fix even in Python repo
    r_explicit = res_py.resolve("/gstack-ios-fix", prefer="gstack-ios-fix", force_route=True)
    assert any(s.name == "gstack-ios-fix" for s in r_explicit.selected_skills)

    # 2. CI repo unlocks gstack-ci-audit
    res_ci = SkillResolver(idx, workspace_root=ci_repo, taste_profile=TasteProfile(), enable_efficacy_bias=False)
    r_ci_allowed = res_ci.resolve("Audit GitHub Actions CI workflows and runner spend")
    assert any(s.name == "gstack-ci-audit" for s in r_ci_allowed.selected_skills)

    # 3. iOS repo unlocks gstack-ios-fix
    res_ios = SkillResolver(idx, workspace_root=ios_repo, taste_profile=TasteProfile(), enable_efficacy_bias=False)
    r_ios_allowed = res_ios.resolve("Fix this iOS Swift bug on iPhone")
    assert any(s.name == "gstack-ios-fix" for s in r_ios_allowed.selected_skills)


def test_confidence_direct_vs_shortlist_and_hook_adapter_budgets(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    # Two closely competing review skills -> close tie -> shortlist
    _write_skill(
        skills_dir,
        "gstack-review",
        "gstack-review",
        "Review branch diff before landing changes.",
        category="decision.review",
        tags=["review", "diff", "branch"],
        priority=76,
        body="X" * 6000,  # large runbook (>4500B), pointer in direct mode, never inlined in shortlist
    )
    _write_skill(
        skills_dir,
        "code-review",
        "code-review",
        "Review branch diff changes along Standards and Spec axes.",
        category="decision.review",
        tags=["review", "diff", "branch"],
        priority=76,
        body="Small body\n",
    )
    # Distinct specialist -> wide margin -> direct
    _write_skill(
        skills_dir,
        "karpathy-autoresearch",
        "karpathy-autoresearch",
        "Overnight autonomous experiment hill-climbing with program.md and results.tsv.",
        category="research.experiment",
        tags=["autoresearch", "experiment", "overnight", "program-md", "results-tsv"],
        priority=82,
        body="Compact protocol step 1.",
    )
    for i in range(25):
        _write_skill(skills_dir, f"filler-{i:02d}", f"filler-{i:02d}", f"Filler utility {i}", tags=[f"fill{i}"])

    idx = SkillIndexer([skills_dir])
    idx.scan()
    resolver = SkillResolver(idx, max_skills=3, taste_profile=TasteProfile(), enable_efficacy_bias=False, enable_triad=False)
    adapter = get_adapter("antigravity-hook")
    assert isinstance(adapter, AntigravityHookAdapter)

    # 1. Close tie -> shortlist
    r_tie = resolver.resolve("Review branch diff changes")
    assert r_tie.dispatch_mode == "shortlist"
    assert r_tie.confidence == "medium"
    pl_tie = adapter.build_payload(
        r_tie,
        "Review branch diff changes",
        shortlist_candidates=[idx.get_skill("gstack-review"), idx.get_skill("code-review")],
    )
    msg_tie = json.loads(adapter.format_output(pl_tie))["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<taxonomy-shortlist" in msg_tie
    assert "XXXX" not in msg_tie
    assert len(msg_tie.encode("utf-8")) <= 1400

    # 2. Clear margin -> direct
    r_clear = resolver.resolve("Run an overnight karpathy autoresearch experiment loop with program.md and results.tsv")
    assert r_clear.dispatch_mode == "direct"
    assert r_clear.confidence == "high"
    pl_clear = adapter.build_payload(r_clear, "autoresearch")
    msg_clear = json.loads(adapter.format_output(pl_clear))["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert '<taxonomy-dispatch tier="T2" confidence="high" mode="direct">' in msg_clear
    assert "Compact protocol step 1." in msg_clear
    assert len(msg_clear.encode("utf-8")) <= 10000

    # 3. Direct mode pointer card for large >4500B skill
    r_ptr = resolver.resolve("/gstack-review", prefer="gstack-review", force_route=True)
    assert r_ptr.dispatch_mode == "direct"
    pl_ptr = adapter.build_payload(r_ptr, "/gstack-review")
    msg_ptr = json.loads(adapter.format_output(pl_ptr))["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Read full runbook before acting" in msg_ptr
    assert "XXXX" not in msg_ptr
    assert len(msg_ptr.encode("utf-8")) <= 10000


def test_get_default_taste_path_priority_and_workspace_switch(tmp_path: Path, monkeypatch) -> None:
    fake_home = tmp_path / "home"
    agy_taste = fake_home / ".gemini" / "antigravity" / "taste.json"
    tax_taste = fake_home / ".gemini" / "taxonomy" / "taste.json"
    agy_taste.parent.mkdir(parents=True)
    tax_taste.parent.mkdir(parents=True)
    agy_taste.write_text('{"version": 1}', encoding="utf-8")
    tax_taste.write_text('{"version": 1}', encoding="utf-8")

    monkeypatch.delenv("TAXONOMY_HOME", raising=False)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    assert get_default_taste_path() == agy_taste.resolve()

    custom_home = tmp_path / "override_tax"
    monkeypatch.setenv("TAXONOMY_HOME", str(custom_home))
    assert get_default_taste_path() == (custom_home / "taste.json").resolve()

    # Verify dispatch_prompt refreshes workspace fingerprint on workspace_root switch
    skills_dir = tmp_path / "skills"
    _write_skill(
        skills_dir,
        "gstack-ci-audit",
        "gstack-ci-audit",
        "Audit GitHub Actions CI workflows and cache performance.",
        category="decision.review",
        tags=["ci", "github-actions", "workflows", "audit"],
    )
    _write_skill(
        skills_dir,
        "tdd",
        "tdd",
        "Test-driven development workflows for Python and CI.",
        category="verification.qa",
        tags=["tdd", "testing", "pytest"],
    )

    ws_no_ci = tmp_path / "ws_no_ci"
    ws_no_ci.mkdir()
    (ws_no_ci / "pyproject.toml").write_text("[project]\nname='noci'\n", encoding="utf-8")

    ws_with_ci = tmp_path / "ws_with_ci"
    ws_with_ci.mkdir()
    (ws_with_ci / "pyproject.toml").write_text("[project]\nname='ci'\n", encoding="utf-8")
    (ws_with_ci / ".github" / "workflows").mkdir(parents=True)
    (ws_with_ci / ".github" / "workflows" / "ci.yml").write_text("on: [push]\n", encoding="utf-8")

    prev_idx, prev_res, prev_key = hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY
    try:
        hook_mod.init_dispatcher(skills_roots=[skills_dir], workspace_root=ws_no_ci)
        res1 = hook_mod.dispatch_prompt(
            "Audit GitHub Actions CI workflows",
            skills_roots=[skills_dir],
            workspace_root=ws_no_ci,
            force_route=True,
        )
        assert all(s.name != "gstack-ci-audit" for s in res1.selected_skills)

        res2 = hook_mod.dispatch_prompt(
            "Audit GitHub Actions CI workflows",
            skills_roots=[skills_dir],
            workspace_root=ws_with_ci,
            force_route=True,
        )
        assert any(s.name == "gstack-ci-audit" for s in res2.selected_skills)
    finally:
        hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY = prev_idx, prev_res, prev_key


# =========================================================================
# 25-Prompt Live Golden Eval (2-tier Plugins + Pool + Antigravity Taste)
# =========================================================================


def _measure_always_on_stack_tokens(plugins_dir: Path) -> tuple[int, float]:
    import re
    import yaml

    total_chars = 0
    count = 0
    for pname in ("astack", "mstack"):
        sdir = plugins_dir / pname / "skills"
        if not sdir.is_dir():
            continue
        for entry in sorted(sdir.iterdir()):
            skill_md = entry / "SKILL.md"
            if not entry.is_dir() or not skill_md.is_file():
                continue
            txt = skill_md.read_text(encoding="utf-8")
            m = re.match(r"^---\s*\n(.*?)\n---", txt, re.DOTALL)
            fm = yaml.safe_load(m.group(1)) if m else {}
            name = str(fm.get("name") or entry.name).strip()
            desc = str(fm.get("description") or "").strip()
            total_chars += len(f"- {name} ({skill_md}): {desc}\n")
            count += 1
    return count, total_chars / 4.0


def test_live_2tier_25_prompt_golden_eval(tmp_path: Path, monkeypatch) -> None:
    """Validate 2-tier layout, <=1,000 always-on stack tokens, taste tie-breakers, and 25 golden prompts."""
    home = Path.home()
    plugins_dir = home / ".gemini" / "config" / "plugins"
    pool_dir = home / ".gemini" / "taxonomy" / "pool"
    taste_path = home / ".gemini" / "antigravity" / "taste.json"

    if not (pool_dir / "gstack" / "skills").is_dir() or not (pool_dir / "pstack" / "skills").is_dir():
        pytest.skip("Live 2-tier stack pool not installed on this runner")

    # 1. Verify 2-tier disk separation (gstack/pstack moved out of plugins/ into pool/)
    assert not (plugins_dir / "gstack").exists(), "gstack should live in Taxonomy pool, not always-on plugins"
    assert not (plugins_dir / "pstack").exists(), "pstack should live in Taxonomy pool, not always-on plugins"
    assert (plugins_dir / "astack" / "skills").is_dir()
    assert (plugins_dir / "mstack" / "skills").is_dir()
    assert (pool_dir / "mstack-pool" / "skills").is_dir()

    # 2. Always-on plugin token budget strictly <= 1,000 tokens
    always_on_count, always_on_tokens = _measure_always_on_stack_tokens(plugins_dir)
    assert always_on_count == 14
    assert always_on_tokens <= 1000.0, f"Always-on astack+mstack headers = {always_on_tokens:.1f} tokens > 1000"

    # 3. Validate starter taste.json
    assert taste_path.is_file()
    prof = load_taste_file(taste_path, source_label="user")
    assert prof is not None and not prof.is_empty()

    # 4. Prepare isolated workspaces (Python backend, Python+CI, Next.js web, Xcode iOS)
    py_be = tmp_path / "py_be"
    py_be.mkdir()
    (py_be / "pyproject.toml").write_text("[project]\nname='be'\ndependencies=['fastapi','pytest']\n", encoding="utf-8")

    py_ci = tmp_path / "py_ci"
    py_ci.mkdir()
    (py_ci / "pyproject.toml").write_text("[project]\nname='ci'\ndependencies=['pytest']\n", encoding="utf-8")
    (py_ci / ".github" / "workflows").mkdir(parents=True)
    (py_ci / ".github" / "workflows" / "ci.yml").write_text("on: [push]\n", encoding="utf-8")

    ios_app = tmp_path / "ios_app"
    ios_app.mkdir()
    (ios_app / "MyApp.xcodeproj").mkdir()
    (ios_app / "App.swift").write_text("import SwiftUI\n", encoding="utf-8")

    web_app = tmp_path / "web_app"
    web_app.mkdir()
    (web_app / "package.json").write_text(
        json.dumps({"dependencies": {"next": "14.2.0", "react": "18.3.0", "tailwindcss": "3.4.0"}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "hook_state.json"))
    prev_idx, prev_res, prev_key = hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY

    try:
        hook_mod.init_dispatcher(max_skills=3)

        golden_cases = [
            # --- 4 Casual Turns (0 Taxonomy tokens) ---
            ("casual", "Hey thanks!", None, {}),
            ("casual", "ok sounds good", None, {}),
            ("casual", "What is the capital of France?", None, {}),
            ("casual", "Explain how Python generators work", None, {}),
            # --- 4 Explicit /slash Commands (direct mode, <= 10KB) ---
            ("direct", "/gstack-review check my diff", py_be, {"must_contain": ["gstack-review"]}),
            ("direct", "/poteto-mode refactor this module", py_be, {"must_contain": ["poteto-mode"]}),
            ("direct", "/karpathy-guidelines simplify this service", py_be, {"must_contain": ["karpathy-guidelines"]}),
            ("direct", "/grill-me on this billing state machine", py_be, {"must_contain": ["grill-me"]}),
            # --- 7 High-Confidence Natural Language Hits (direct mode, <= 10KB) ---
            ("direct", "Set up an overnight karpathy autoresearch experiment loop with program.md and results.tsv", py_be, {"must_contain": ["karpathy-autoresearch"]}),
            ("direct", "Run gstack office hours to pressure-test this startup product idea", None, {"must_contain": ["gstack-office-hours"]}),
            ("direct", "Use TDD red-green-refactor to implement this payment parser", py_be, {"must_contain": ["tdd"]}),
            ("direct", "Check the blast radius of this database migration diff before it ships", py_be, {"must_contain": ["blast-radius"]}),
            ("direct", "Build and design a clean marketing portfolio landing page", web_app, {"must_contain": ["design-taste-frontend"]}),
            ("direct", "Unslop and cleanup this messy AI-generated vibecoded screen", web_app, {"must_contain": ["unslop"]}),
            ("direct", "Ship this branch: merge main, run tests, bump VERSION and CHANGELOG, and open a PR", py_ci, {"must_contain": ["gstack-ship"]}),
            # --- 5 Close-Tie Shortlists (<taxonomy-shortlist, <= 1,400B) ---
            ("shortlist", "Review my branch changes before merging", py_be, {"must_contain": ["gstack-review", "code-review"]}),
            ("shortlist", "Help me plan and design this new feature architecture", None, {"must_contain": ["grill-me"]}),
            ("shortlist", "Debug why this service keeps failing in production", py_be, {"must_contain": ["diagnosing-bugs"]}),
            ("shortlist", "Run a browser QA test on my localhost app and fix visual bugs", web_app, {"must_contain": ["gstack-qa"]}),
            ("shortlist", "Teach me how this codebase architecture works", py_be, {"must_contain": ["code-mentor", "teach"]}),
            # --- 5 Repo-Aware Filtering Checks ---
            ("routed", "Fix this iOS Swift bug on my iPhone app", py_be, {"must_not_contain": ["gstack-ios-fix", "gstack-ios-qa"]}),
            ("routed", "Audit our GitHub Actions CI pipeline speed and runner spend", py_be, {"must_not_contain": ["gstack-ci-audit"]}),
            ("routed", "Refactor the database table and settings validation export in SQL", py_be, {"must_not_contain": ["design-taste-frontend", "impeccable", "frontend-ui-engineering"]}),
            ("direct", "Audit our GitHub Actions CI pipeline speed and runner spend", py_ci, {"must_contain": ["gstack-ci-audit"]}),
            ("routed", "Fix this iOS Swift bug on my iPhone app", ios_app, {"must_contain": ["gstack-ios-fix"]}),
        ]
        assert len(golden_cases) == 25

        for idx, (expected_kind, prompt, ws, checks) in enumerate(golden_cases):
            payload = {
                "conversationId": f"golden-{idx}",
                "lastUserInput": prompt,
                "workspacePaths": [str(ws)] if ws else [],
            }
            out = json.loads(run_hook(raw_stdin=json.dumps(payload)))

            if expected_kind == "casual":
                assert out == {}, f"Case {idx} expected {{}}, got {out}"
                continue

            assert "injectSteps" in out and out["injectSteps"], f"Case {idx} failed to inject for: {prompt}"
            msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
            byte_len = len(msg.encode("utf-8"))

            if expected_kind == "direct":
                assert '<taxonomy-dispatch' in msg and 'mode="direct">' in msg, f"Case {idx} expected direct mode:\n{msg}"
                assert byte_len <= 10000, f"Case {idx} exceeded 10,000B budget ({byte_len}B)"
            elif expected_kind == "shortlist":
                assert "<taxonomy-shortlist" in msg, f"Case {idx} expected shortlist mode:\n{msg}"
                assert byte_len <= 1400, f"Case {idx} shortlist exceeded 1,400B ({byte_len}B)"
                assert "Read full runbook" not in msg
            elif expected_kind == "routed":
                assert byte_len <= 10000, f"Case {idx} exceeded 10,000B budget ({byte_len}B)"

            for needle in checks.get("must_contain", []):
                assert needle in msg, f"Case {idx} missing '{needle}' in:\n{msg}"
            for forbidden in checks.get("must_not_contain", []):
                assert forbidden not in msg, f"Case {idx} leaked forbidden '{forbidden}' in:\n{msg}"
    finally:
        hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY = prev_idx, prev_res, prev_key
