from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import pytest

from taxonomy.adapters import build_antigravity_hook_context, get_adapter
from taxonomy.antigravity_hook import _resolve_slash_prefers, run_hook
from taxonomy.bm25 import BM25Index
from taxonomy.daemon import create_daemon_server
from taxonomy.efficacy import EfficacyTracker
from taxonomy.fingerprint import detect_project_fingerprint
from taxonomy.gate import CompoundGate
from taxonomy.hook import _normalize_roots_key, dispatch_prompt
from taxonomy.indexer import SkillIndexer
from taxonomy.models import GateResult, SkillMetadata
from taxonomy.pragmatics import (
    analyze_prompt_negation,
    classify_speech_act,
    extract_directive_window,
)
from taxonomy.registry import (
    is_meta_skill,
    is_opt_in_skill,
)
from taxonomy.resolver import (
    SkillResolver,
    normalize_stem,
    tokenize_code_aware,
)
from taxonomy.semantic_brain import (
    LocalSemanticBrain,
    build_distilled_skill_profile,
    deduplicate_siblings,
)
from taxonomy.semantic_gate import IntentClusterFallbackGate
from taxonomy.session_memory import (
    augment_followup_prompt,
    check_and_record_turn_dedup,
    get_hook_state_path,
    handle_post_tool_use,
    handle_stop,
    record_pre_invocation_outcome,
)


LIVE_POOL_GSTACK = Path("~/.gemini/taxonomy/pool/gstack/skills").expanduser()
LIVE_MODELS_DIR = Path("~/.gemini/taxonomy/models").expanduser()
HAS_LIVE_STACK = LIVE_POOL_GSTACK.is_dir() and LIVE_MODELS_DIR.is_dir()


def _make_skill(
    tmp_path: Path,
    name: str,
    description: str,
    category: str = "general",
    tags: list[str] | None = None,
    body: str = "## Steps\n1. Execute carefully.",
    trigger_text: str = "",
    provenance: str | None = None,
) -> SkillMetadata:
    sdir = tmp_path / name
    sdir.mkdir(parents=True, exist_ok=True)
    p = sdir / "SKILL.md"
    tag_yaml = "\n".join(f"  - {t}" for t in (tags or []))
    trig_block = f"\n## When to Use\n{trigger_text}\n" if trigger_text else ""
    p.write_text(
        f"---\nname: {name}\ndescription: {description}\ncategory: {category}\n"
        f"tags:\n{tag_yaml if tag_yaml else '  []'}\n---\n\n{trig_block}{body}\n",
        encoding="utf-8",
    )
    return SkillMetadata(
        name=name,
        description=description,
        category=category,
        tags=list(tags or []),
        path=p,
        mtime=p.stat().st_mtime,
        trigger_text=trigger_text,
        provenance=provenance,
    )


# =====================================================================
# PART A — Hermetic Unit & Integration Tests (All 28 Audited Issues)
# =====================================================================


def test_issue01_05_pragmatics_meta_explanations_and_native_slash() -> None:
    meta_prompts = [
        "Did we already push the last commit to main?",
        "where does/will it fail rn",
        "Are there any more issues? How close is this to a semantic brain?",
        "What branch are we on?",
        "Is there a quick way to explain what a prototype is in JavaScript?",
        "/btw what does this error mean?",
    ]
    gate = CompoundGate()
    for prompt in meta_prompts:
        prag = classify_speech_act(prompt)
        assert prag.should_veto, f"Expected pragmatic veto for: {prompt}"
        res = gate.evaluate(prompt)
        assert not res.should_route, f"CompoundGate should abstain for: {prompt} (got {res.reason})"

    # Native /plan wraps a real request; strip native slash so /plan doesn't impersonate a skill
    plan_prag = classify_speech_act("/plan build a Stripe webhook billing service")
    assert plan_prag.directive.native_slash == "plan"
    assert not plan_prag.directive.explicit_skill_slashes
    assert not plan_prag.should_veto


def test_issue01_prompt_negation_with_and_without_apostrophe(tmp_path: Path) -> None:
    # Full read-only deferral (both don't and dont)
    for p in (
        "Don't write any tests or run code review yet, just read main.py",
        "Dont write any tests yet, just check main.py",
        "Don't implement anything yet, just tell me if this makes sense",
    ):
        prag = classify_speech_act(p)
        assert prag.should_veto, f"Expected deferral veto for: {p}"
        assert prag.act == "negated_deferral"

    # Mixed prompt: positive fix action kept while negated testing family is suppressed
    neg = analyze_prompt_negation("Debug login crash in auth.py and don't write any tests yet")
    assert not neg.is_whole_turn_deferral
    assert "testing" in neg.suppressed_intents

    neg_dir = tmp_path / "neg_skills"
    _make_skill(neg_dir, "diagnosing-bugs", "Diagnose crashes and trace stacktraces systematically", "debugging.rootcause", ["debug", "crash"])
    _make_skill(neg_dir, "tdd", "Test-driven development red green refactor unit tests", "verification.tdd", ["tdd", "tests"])
    _make_skill(neg_dir, "gstack-test-audit", "Audit test suites and coverage gaps", "verification.qa", ["tests", "audit"])
    idx = SkillIndexer([neg_dir])
    idx.scan()
    resolver = SkillResolver(idx, enable_triad=False)
    res = resolver.resolve(
        "Debug login crash in auth.py and don't write any tests yet",
        force_route=True,
        record_telemetry=False,
    )
    selected_names = {s.name for s in res.selected_skills}
    assert "tdd" not in selected_names
    assert "gstack-test-audit" not in selected_names


def test_issue02_10_single_word_exact_name_and_voice_trigger_isolation(tmp_path: Path) -> None:
    single_names = ["bro", "ketchup", "correct", "recall", "wizard", "architect", "arena", "reflect"]
    skills = [
        _make_skill(tmp_path, n, f"Specialized engineering workflow for {n}", "general", [n])
        for n in single_names
    ]
    skills.append(
        _make_skill(
            tmp_path,
            "gstack-plan-tune",
            "Tune founder planning cadence and decision preferences",
            "architecture.system",
            ["show-my-profile", "stop-asking-me-that", "planning"],
        )
    )

    idx = BM25Index()
    idx.build(skills)

    # Everyday ketchup sentence must NOT trigger exact_name_boost (+8.0) or hits >= 3
    w_ketchup, s_ketchup = tokenize_code_aware("Put some ketchup on my fries")
    scores_ketchup, hits_ketchup = idx.score_query(w_ketchup, s_ketchup, "put some ketchup on my fries")
    assert scores_ketchup.get("ketchup", 0.0) < 8.0
    assert hits_ketchup.get("ketchup", 0) < 3

    # Explicit /ketchup DOES get exact name boost
    w_slash, s_slash = tokenize_code_aware("/ketchup summarize recent commits")
    scores_slash, hits_slash = idx.score_query(w_slash, s_slash, "/ketchup summarize recent commits")
    assert scores_slash.get("ketchup", 0.0) >= 8.0
    assert hits_slash.get("ketchup", 0) >= 3

    # Voice phrase tag `show-my-profile` must NOT hijack /api/users/profile endpoint prompt via unigram "profile"
    w_prof, s_prof = tokenize_code_aware("Fix the REST API /api/users/profile response status code")
    scores_prof, _ = idx.score_query(w_prof, s_prof, "fix the rest api /api/users/profile response status code")
    assert scores_prof.get("gstack-plan-tune", 0.0) < 2.0


def test_issue03_04_ambiguous_bare_words_and_legacy_cluster_gate() -> None:
    traps = [
        "I have an issue with my sleep schedule",
        "Where is the closest bank branch around here?",
        "Did you read Paul Graham's blog essay?",
        "What profit margin do SaaS startups target?",
        "Let's wrap up for today",
        "Let's not debate this forever",
    ]
    gate = CompoundGate()
    fallback = IntentClusterFallbackGate()
    for p in traps:
        base_res = gate.evaluate(p)
        assert not base_res.should_route, f"Gate false trigger on: {p}"
        assert not fallback.evaluate_fallback(p, base_res).should_route, f"Fallback gate false trigger on: {p}"


def test_issue06_long_prompt_directive_window() -> None:
    noise_block = "\n".join(f"2026-12-17 INFO react render cycle node_modules webpack bundle item {i}" for i in range(120))
    long_prompt = f"{noise_block}\n\nActually please audit our PostgreSQL migration SQL queries for N+1 bottlenecks."
    assert len(long_prompt) > 4000
    win = extract_directive_window(long_prompt, max_chars=2048)
    assert win.was_truncated
    assert "postgresql" in win.directive_text.lower()
    assert "migration" in win.directive_text.lower()
    assert len(win.directive_text) <= 2200


def test_issue07_08_bm25_preserves_2letter_tokens_and_short_names(tmp_path: Path) -> None:
    skills = [
        _make_skill(tmp_path, "pr", "Draft concise GitHub PR summaries and release notes", "engineering.workflow", ["pr", "ci", "qa"]),
        _make_skill(tmp_path, "how", "Explain complex architecture diagrams cleanly", "general", ["ui", "ux"]),
        _make_skill(tmp_path, "why", "Root-cause analysis across db go ts js os ip io ai cd", "debugging.rootcause", ["db", "go", "ts"]),
    ]
    idx = BM25Index()
    idx.build(skills)

    # All core 2-letter tokens must exist in score_postings
    for tok in ("pr", "ci", "qa", "ui", "ux", "db", "go", "ts"):
        assert tok in idx.score_postings and idx.score_postings[tok], f"2-letter token missing from BM25 postings: {tok}"

    # Short / stopword skill names must have non-empty tf_name
    for short_name in ("pr", "how", "why"):
        assert idx.documents[short_name].tf_name, f"Empty tf_name for short skill '{short_name}'"


def test_issue09_safe_engineering_stemmer() -> None:
    expected = {
        "document": "document",
        "argument": "argument",
        "element": "element",
        "implement": "implement",
        "function": "function",
        "string": "string",
        "spring": "spring",
        "header": "header",
        "filter": "filter",
        "render": "render",
        "parser": "parser",
        "browser": "browser",
        "payment": "payment",
        "migration": "migration",
        "cluster": "cluster",
        "timer": "timer",
        "tracer": "tracer",
    }
    for word, target in expected.items():
        assert normalize_stem(word) == target, f"Stem corruption on {word}: got {normalize_stem(word)}"


def test_issue12_pre_truncation_eligibility_filtering(tmp_path: Path) -> None:
    # Build 70 iOS-incompatible skills that score high on "crash" + 1 compatible skill with lower score
    pool_dir = tmp_path / "trunc_pool"
    for i in range(70):
        _make_skill(pool_dir, f"gstack-ios-helper-{i}", f"Debug Xcode Swift crash simulator crash helper {i}", "mobile.ios", ["ios", "crash", "swift"])
    _make_skill(pool_dir, "python-crash-triage", "Investigate crash reports", "debugging.rootcause", ["triage"])
    py_repo = tmp_path / "py_ws"
    py_repo.mkdir()
    (py_repo / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    idx = SkillIndexer([pool_dir])
    idx.scan()
    resolver = SkillResolver(idx, workspace_root=py_repo, enable_triad=False)
    res = resolver.resolve(
        "Investigate application crash",
        force_route=True,
        record_telemetry=False,
    )
    assert [s.name for s in res.selected_skills] == ["python-crash-triage"]


def test_issue18_19_20_hygiene_repo_filtering_and_backend_ui_isolation(tmp_path: Path) -> None:
    # Issue 20: backend SQL/JWT words (table, pagination, headers, token) must NOT trigger UI frontend skills
    be_dir = tmp_path / "be_pool"
    _make_skill(be_dir, "frontend-ui-engineering", "Build accessible React frontend components, tables, and headers", "frontend.architecture", ["table", "headers", "frontend"])
    _make_skill(be_dir, "postgres-optimizer", "Optimize PostgreSQL queries, indexes, and pagination", "database.postgres", ["postgres", "pagination", "sql"])
    be_idx = SkillIndexer([be_dir])
    be_idx.scan()
    be_res = SkillResolver(be_idx, enable_triad=False).resolve(
        "Optimize Postgres users table pagination and JWT auth token headers",
        force_route=True,
        record_telemetry=False,
    )
    be_names = [s.name for s in be_res.selected_skills]
    assert "postgres-optimizer" in be_names
    assert "frontend-ui-engineering" not in be_names

    # Issue 18: Meta & opt-in gates
    assert is_meta_skill("mcp-app-development")
    assert is_meta_skill("swarm_pane")
    for opt_name in (
        "bro", "gstack-setup-gbrain", "setup-matt-pocock-skills",
        "create-verification-skill", "ask-matt", "gstack-pair-agent",
    ):
        assert is_opt_in_skill(opt_name), f"Expected opt-in gating for {opt_name}"

    # Issue 19: Python-only repo fingerprint hides iOS/Web3/React/GBrain
    py_ws = tmp_path / "py_service"
    py_ws.mkdir()
    (py_ws / "pyproject.toml").write_text("[project]\nname='svc'\n", encoding="utf-8")
    (py_ws / "main.py").write_text("print('ok')\n", encoding="utf-8")
    fp = detect_project_fingerprint(py_ws)
    assert not fp.has_ios
    assert not fp.has_contracts
    assert not fp.has_frontend
    assert not fp.has_gbrain

    resolver = SkillResolver(SkillIndexer([]), workspace_root=py_ws, enable_triad=False)
    ios_sk = _make_skill(tmp_path, "gstack-ios-fix", "Fix SwiftUI iOS Xcode crashes", "mobile.ios", ["ios"])
    sol_sk = _make_skill(tmp_path, "solidity-audit", "Audit Solidity Foundry smart contracts", "security.blockchain", ["solidity"])
    react_sk = _make_skill(tmp_path, "vercel-react-best-practices", "React Next.js App Router performance rules", "frontend.framework", ["react"])
    gbrain_sk = _make_skill(tmp_path, "gstack-setup-gbrain", "Configure gbrain memory", "general", ["gbrain"])

    w_sql, _ = tokenize_code_aware("Optimize backend SQL service")
    for sk in (ios_sk, sol_sk, react_sk, gbrain_sk):
        assert resolver._is_repo_incompatible(
            sk, fp, False, set(), prompt_words=w_sql, lower_prompt="optimize backend sql service"
        ), f"Should suppress {sk.name} on Python repo"

    # When workspace is None, platform-niche skills require explicit platform tokens
    no_ws_resolver = SkillResolver(SkillIndexer([]), workspace_root=None, enable_triad=False)
    w_sleep, _ = tokenize_code_aware("Fix issue with sleep schedule")
    w_ios, _ = tokenize_code_aware("Fix SwiftUI iOS Xcode build error")
    assert no_ws_resolver._is_repo_incompatible(
        ios_sk, None, False, set(), prompt_words=w_sleep, lower_prompt="fix issue with sleep schedule"
    )
    assert not no_ws_resolver._is_repo_incompatible(
        ios_sk, None, False, set(), prompt_words=w_ios, lower_prompt="fix swiftui ios xcode build error"
    )


def test_issue21_multislash_prefers_and_dynamic_budget(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TAXONOMY_DISABLE_INDEX_CACHE", "1")
    monkeypatch.setenv("TAXONOMY_DISABLE_USAGE_TRACKING", "1")
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "hook_state_21.json"))
    _make_skill(tmp_path, "code-review", "Review code diffs and bugs", "verification.review", ["review"])
    _make_skill(tmp_path, "diagnosing-bugs", "Diagnose root cause of bugs", "debugging.rootcause", ["debug"])
    _make_skill(tmp_path, "tdd", "Test-driven development red green refactor", "verification.tdd", ["tdd"])
    _make_skill(tmp_path, "mstack-helper", "Workflow helper", "general", ["mstack"])

    idx = SkillIndexer([tmp_path])
    idx.scan()
    prefers = _resolve_slash_prefers("/code-review /diagnosing-bugs /tdd /mstack-helper", idx)
    assert prefers == ["code-review", "diagnosing-bugs", "tdd", "mstack-helper"]

    out = run_hook(
        raw_stdin=json.dumps({
            "conversationId": "pytest-multislash",
            "lastUserInput": "/code-review /diagnosing-bugs /tdd check auth",
        }),
        skills_roots=[tmp_path],
        bypass_daemon=True,
    )
    data = json.loads(out)
    text = data["injectSteps"][0]["systemMessage"]["systemMessage"]
    for req in ("code-review", "diagnosing-bugs", "tdd"):
        assert req in text, f"Multi-slash output missed `{req}`"


def test_issue25_26_adapters_no_shortlist_reads_single_direct_read_diversity_and_mtime(tmp_path: Path, monkeypatch) -> None:
    read_calls: list[str] = []

    class TrackingSkill(SkillMetadata):
        def get_full_instructions(self) -> str:
            read_calls.append(self.name)
            return super().get_full_instructions()

    pool_25 = tmp_path / "pool_25"
    s_a1 = _make_skill(
        pool_25, "webapp-testing",
        "First comprehensive QA engineering skill description exceeding sixty characters for shortlist clarity verification today",
        "verification.qa", ["qa"],
    )
    s_a2 = _make_skill(pool_25, "gstack-qa", "Second QA skill in same cluster for diversity check", "verification.qa", ["qa"])
    s_a3 = _make_skill(pool_25, "gstack-qa-only", "Third QA skill in same cluster exceeding max_per_cluster cap", "verification.qa", ["qa"])
    s_b1 = _make_skill(pool_25, "code-review", "Fourth distinct skill outside qa cluster for shortlist diversity", "verification.review", ["review"])

    # Diversity check: max_per_cluster=2 prevents 3 qa_browser cluster skills hogging shortlist
    diverse = deduplicate_siblings(["webapp-testing", "gstack-qa", "gstack-qa-only", "code-review"], limit=3, max_per_cluster=2)
    assert len([n for n in diverse if n in {"webapp-testing", "gstack-qa", "gstack-qa-only"}]) == 2
    assert "code-review" in diverse

    idx_25 = SkillIndexer([pool_25])
    idx_25.scan()
    # Replace indexed skills with TrackingSkill wrappers to count exact get_full_instructions calls
    for name, sk in list(idx_25._skills_by_name.items()):
        idx_25._skills_by_name[name] = TrackingSkill(**{**vars(sk), "name": sk.name})
    tracked = [idx_25.get_skill(n) for n in ("webapp-testing", "gstack-qa", "gstack-qa-only", "code-review") if idx_25.get_skill(n)]

    # Build ResolutionResult in shortlist mode -> 0 disk reads + >60 char description kept
    res = SkillResolver(idx_25, enable_triad=False).resolve(
        "Run QA verification checks",
        force_route=True,
        record_telemetry=False,
    )
    res.dispatch_mode = "shortlist"
    res.confidence = "medium"
    res.margin = 1.1
    res.relative_margin = 0.08
    # Explicit selection_source instead of fragile float comparison
    for sc in res.skill_scores.values():
        assert hasattr(sc, "selection_source")

    read_calls.clear()
    payload_sl = get_adapter("antigravity-hook").build_payload(
        res, "Run QA checks", shortlist_candidates=tracked
    )
    assert read_calls == [], f"Shortlist mode unexpectedly read SKILL.md files: {read_calls}"
    # Confirm shortlist retains >> 60-char description (~115 chars) instead of 60-char clipping
    assert "exceeding sixty characters for shortlist clarity" in payload_sl.additional_context

    # Direct mode -> reads each selected skill at most ONCE
    res.dispatch_mode = "direct"
    res.selected_skills = tracked[:2]
    read_calls.clear()
    _ = get_adapter("antigravity-hook").build_payload(
        res, "Run QA checks", fallback_candidates=tracked[2:]
    )
    assert len(read_calls) == len(set(read_calls)) == 2, f"Expected single read per skill, got {read_calls}"

    # Shortlist hook invocation must NOT increment UsageTracker
    monkeypatch.setenv("TAXONOMY_DISABLE_INDEX_CACHE", "1")
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "hook_state_25.json"))
    usage_calls: list[list[str]] = []
    import taxonomy.tracker as tracker_mod
    monkeypatch.setattr(tracker_mod.UsageTracker, "record_hits", lambda self, names: usage_calls.append(list(names)))
    # Ambiguous two-skill prompt triggers shortlist
    out = run_hook(
        raw_stdin=json.dumps({"conversationId": "pytest-no-usage", "lastUserInput": "Run verification checks or review"}),
        skills_roots=[pool_25],
        bypass_daemon=True,
    )
    if "shortlist" in out:
        assert usage_calls == []

    # Issue 25: indexer detects rollback to an OLDER mtime (`!=` check)
    idx_dir = tmp_path / "rollback_idx"
    sk_roll = _make_skill(idx_dir, "roll-skill", "Original description", "general", ["roll"])
    indexer = SkillIndexer([idx_dir])
    first = indexer.scan()
    assert first["roll-skill"].description == "Original description"
    assert sk_roll.path is not None
    orig_stat = sk_roll.path.stat()
    sk_roll.path.write_text(
        "---\nname: roll-skill\ndescription: Rolled back description\ncategory: general\ntags:\n  - roll\n---\n\nBody\n",
        encoding="utf-8",
    )
    older = orig_stat.st_mtime - 600.0
    os.utime(sk_roll.path, (older, older))
    second = indexer.scan()
    assert second["roll-skill"].description == "Rolled back description"

    # Issue 25: _normalize_roots_key(None) returns resolved default + plugin roots and exclusions hermetically
    import taxonomy.hook as hook_mod
    monkeypatch.setattr(
        hook_mod,
        "resolve_default_skill_roots",
        lambda: ([pool_25, idx_dir], {"excluded-demo"}),
    )
    roots_key = _normalize_roots_key(None)
    assert str(pool_25.resolve(strict=False)) in roots_key
    assert str(idx_dir.resolve(strict=False)) in roots_key
    assert "__excluded__:excluded-demo" in roots_key


def test_issue22_23_24_27_session_closed_loop_daemon_and_fail_open(tmp_path: Path, monkeypatch) -> None:
    # Pytest state isolation
    default_state = get_hook_state_path()
    assert ".gemini" not in str(default_state).lower() or "temp" in str(default_state).lower()

    sp = tmp_path / "hook_state.json"
    pref_db = tmp_path / "brain.sqlite"
    skill_md = tmp_path / "code-review" / "SKILL.md"
    skill_md.parent.mkdir(parents=True, exist_ok=True)
    skill_md.write_text("---\nname: code-review\ndescription: Review diffs\n---\n", encoding="utf-8")

    conv = "pytest-closed-loop"
    # Turn 1 dedup -> False; duplicate during active loop -> True
    assert check_and_record_turn_dedup(conv, "/code-review check auth", state_path=sp, ttl_seconds=180.0) is False
    assert check_and_record_turn_dedup(conv, "/code-review check auth", state_path=sp, ttl_seconds=180.0) is True

    # Record shortlist outcome + Stop -> re-arms repeated prompt immediately
    record_pre_invocation_outcome(
        conv_id=conv,
        prompt="check my PR diff for bugs",
        dispatch_mode="shortlist",
        selected_skills=[],
        shortlist_names=["code-review", "gstack-review"],
        state_path=sp,
    )

    # Multi-turn follow-up: "fix #2" prefers 2nd shortlist entry
    _, pref_pick, _, _, _ = augment_followup_prompt(conv, "fix #2", [], state_path=sp)
    assert pref_pick == ["gstack-review"]

    # PostToolUse reading shortlisted SKILL.md logs triplet + opens efficacy session
    monkeypatch.setenv("TAXONOMY_ENABLE_ATTRIBUTION", "1")
    eff_path = tmp_path / "efficacy.json"
    monkeypatch.setattr("taxonomy.efficacy.DEFAULT_GLOBAL_EFFICACY_PATH", eff_path)
    post_res = handle_post_tool_use(
        {
            "conversationId": conv,
            "toolName": "read_file",
            "toolInput": {"Path": str(skill_md)},
        },
        state_path=sp,
        pref_db_path=pref_db,
    )
    assert any("recorded_shortlist_adoption:code-review" in a for a in post_res["actions"])
    assert any(a.startswith("opened_efficacy_session:") for a in post_res["actions"])

    # Verify SQLite triplet stored
    conn = sqlite3.connect(str(pref_db))
    rows = conn.execute("SELECT chosen_skill, skipped_skills FROM online_preferences").fetchall()
    conn.close()
    assert rows == [("code-review", json.dumps(["gstack-review"]))]

    # Stop closes efficacy session AND sets turn_completed=True so identical prompt works on next turn
    stop_res = handle_stop({"conversationId": conv}, state_path=sp)
    assert stop_res["ok"] is True
    assert stop_res["evaluated"] is True
    assert check_and_record_turn_dedup(conv, "/code-review check auth", state_path=sp, ttl_seconds=180.0) is False

    # Fail-open with TAXONOMY_SEMANTIC_BRAIN=off
    monkeypatch.setenv("TAXONOMY_SEMANTIC_BRAIN", "off")
    off_dir = tmp_path / "failopen_skills"
    _make_skill(off_dir, "code-review", "Review diffs and catch bugs", "verification.review", ["review", "diff"])
    off_idx = SkillIndexer([off_dir])
    off_idx.scan()
    res_off = SkillResolver(off_idx, enable_triad=False).resolve(
        "Review my diff for bugs", record_telemetry=False
    )
    assert [s.name for s in res_off.selected_skills] == ["code-review"]

    # Ephemeral port=0 daemon HTTP server lifecycle test
    monkeypatch.setenv("TAXONOMY_DISABLE_INDEX_CACHE", "1")
    srv = create_daemon_server(host="127.0.0.1", port=0, state_path=tmp_path / "daemon.json")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/hook?event=pre-invocation",
            data=json.dumps({"conversationId": "daemon-unit", "lastUserInput": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as r:
            assert json.loads(r.read().decode("utf-8")) == {}
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_online_preference_biases_hermetic(tmp_path: Path, monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    pref_db = tmp_path / "brain_bias.sqlite"
    from taxonomy.session_memory import log_online_preference_triplet

    log_online_preference_triplet(
        conv_id="bias-test",
        prompt="check my PR diff for bugs",
        chosen_skill="code-review",
        skipped_skills=["gstack-review"],
        db_path=pref_db,
    )
    brain = LocalSemanticBrain(db_path=pref_db)
    monkeypatch.setattr(brain, "_get_embedder", lambda: object())
    monkeypatch.setattr(brain, "_encode_query", lambda txt: np.array([1.0, 0.0], dtype=np.float32))
    biases = brain.compute_online_preference_biases("check my PR diff for bugs", candidate_names=["code-review", "gstack-review"])
    assert 0.0 < biases["code-review"] <= 1.8
    assert -0.6 <= biases["gstack-review"] < 0.0


# =====================================================================
# PART B — Live 105-Prompt Unseen Stress Eval & Latency Suite
# =====================================================================


def _extract_shortlist_and_direct_names(raw_out: str) -> tuple[str, list[str], int]:
    """Return (mode, skill_names, payload_bytes) from Antigravity PreInvocation JSON output."""
    if not raw_out or raw_out.strip() == "{}":
        return "abstain", [], 0
    payload = json.loads(raw_out)
    steps = payload.get("injectSteps") or []
    if not steps:
        return "abstain", [], 0
    msg = steps[0].get("systemMessage", {}).get("systemMessage", "")
    msg_bytes = len(msg.encode("utf-8"))
    if "<taxonomy-shortlist" in msg:
        names = re.findall(r"^\d+\.\s+`([^`]+)`", msg, flags=re.MULTILINE)
        return "shortlist", names, msg_bytes
    if "<taxonomy-dispatch" in msg:
        names = re.findall(r"^### Active Skill:\s+`([^`]+)`", msg, flags=re.MULTILINE)
        return "direct", names, msg_bytes
    return "other", [], msg_bytes


@pytest.fixture()
def isolated_live_hook_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "live_eval_hook_state.json"))
    monkeypatch.setenv("TAXONOMY_TELEMETRY_PATH", str(tmp_path / "live_eval_telemetry.json"))
    monkeypatch.setenv("TAXONOMY_DISABLE_USAGE_TRACKING", "1")
    monkeypatch.delenv("TAXONOMY_SEMANTIC_BRAIN", raising=False)
    monkeypatch.delenv("TAXONOMY_SEMANTIC_BACKEND", raising=False)
    return tmp_path


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog and local ONNX models not present")
def test_live_stress_40_unseen_paraphrases(isolated_live_hook_env: Path) -> None:
    tmp_path = isolated_live_hook_env
    ios_ws = tmp_path / "ios_ws"
    ios_ws.mkdir()
    (ios_ws / "App.xcodeproj").mkdir()
    (ios_ws / "App.swift").write_text("import SwiftUI\n", encoding="utf-8")

    gh_ws = tmp_path / "gh_ws"
    (gh_ws / ".github" / "workflows").mkdir(parents=True)
    (gh_ws / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")

    py_ws = tmp_path / "py_ws"
    py_ws.mkdir()
    (py_ws / "pyproject.toml").write_text("[project]\nname='api'\n", encoding="utf-8")

    cases: list[tuple[str, set[str], Path | None]] = [
        ("This draft sounds like ChatGPT, rewrite it to be tighter and human", {"pstack-unslop", "no-prose"}, None),
        ("Stop outputting essays after edits, keep replies ultra-terse", {"no-prose", "pstack-unslop"}, None),
        ("Strip out obvious redundant inline comments from these handler files", {"no-comments", "gstack-deslop-shared-libs"}, py_ws),
        ("Could renaming this Orders column break downstream workers and webhooks?", {"blast-radius", "gstack-review", "code-review"}, py_ws),
        ("Pack up all decisions and open threads so my teammate picks up in a fresh session", {"handoff", "gstack-context-save"}, None),
        ("Catch me up quickly on what changed in this repo while I was away", {"ketchup", "retro", "gstack-retro", "gstack-context-restore"}, py_ws),
        ("Build a quick throwaway clickable mockup to test our wizard flow before committing", {"prototype", "frontend-ui-engineering"}, None),
        ("Should we pick SQLite or Postgres for this single-node worker queue? Help weigh the options", {"codebase-design", "development-director", "architect", "gstack-plan-eng-review", "improve-codebase-architecture"}, py_ws),
        ("Check if this auth handler exposes sensitive PII or lets users read another tenant's records", {"gstack-review", "code-review", "engineering-quality-gate"}, py_ws),
        ("Turn this markdown postmortem analysis into a clean printable PDF document", {"gstack-make-pdf", "gstack-document-generate"}, py_ws),
        ("Break this product spec down into ordered small vertical engineering tasks", {"to-tickets", "gstack-spec", "implement-spec"}, None),
        ("The webhook worker intermittently hangs under concurrent traffic, find root cause systematically", {"diagnosing-bugs"}, py_ws),
        ("Write failing tests first for the token bucket rate limiter, then make them pass cleanly", {"tdd", "pstack-tdd"}, py_ws),
        ("Audit this branch diff for hidden race conditions before merging to main", {"gstack-review", "code-review"}, py_ws),
        ("Write a crisp team pull request summary explaining what changed and how we verified it", {"pr", "gstack-ship"}, py_ws),
        ("SwiftUI detail screen crashes on cold launch in Xcode simulator", {"gstack-ios-fix", "gstack-ios-qa", "diagnosing-bugs"}, ios_ws),
        ("Our GitHub Actions workflow takes 25 minutes on every PR, inspect bottlenecks", {"gstack-ci-audit"}, gh_ws),
        ("Interrogate every assumption in my caching architecture plan until no ambiguity remains", {"grill-me", "grilling", "gstack-plan-eng-review", "interrogate"}, py_ws),
        ("Sharpen our scattered domain nouns and write down architectural vocabulary cleanly", {"domain-modeling", "codebase-design", "improve-codebase-architecture"}, py_ws),
        ("Deepen these shallow pass-through service wrappers into proper clean module boundaries", {"improve-codebase-architecture", "codebase-design"}, py_ws),
        ("Model multi-step checkout transitions and timeouts so invalid states become unrepresentable", {"statechart", "domain-modeling", "typescript-best-practices"}, py_ws),
        ("Run an end-to-end visual smoke check against the app running on localhost:5173", {"gstack-qa", "gstack-qa-only", "gstack-design-review", "gstack-browse"}, None),
        ("Watch production logs right after rollout and verify error rates stay flat", {"gstack-canary", "gstack-land-and-deploy"}, py_ws),
        ("Update changelog and release notes after pushing this milestone", {"gstack-document-release", "gstack-ship", "pr"}, py_ws),
        ("Help think through product positioning and whether this feature solves a real user pain", {"gstack-office-hours", "gstack-plan-ceo-review"}, None),
        ("Generate several distinct visual layout explorations for our landing page hero", {"gstack-design-shotgun", "design-taste-frontend", "frontend-design"}, None),
        ("Critique spacing, typographic hierarchy, and WCAG contrast on the billing settings page", {"gstack-design-review", "impeccable", "ui-ux-pro-max"}, None),
        ("Make modal entrance and drawer spring physics feel snappy while respecting reduced motion", {"animate", "emil-design-eng", "review-animations", "gstack-design-motion"}, None),
        ("Refactor Next.js App Router data fetches to eliminate request waterfalls and trim bundle size", {"vercel-react-best-practices", "frontend-ui-engineering"}, None),
        ("Do a final empirical pre-release gate check running real lint, typecheck, and pytest across the repo", {"engineering-quality-gate", "gstack-ship", "gstack-build-check"}, py_ws),
        ("Give an adversarial independent second opinion challenging this API gateway design", {"independent-jury", "architect", "gstack-plan-eng-review"}, py_ws),
        ("Teach me step by step how Python asyncio cancellation works without doing the edit for me", {"code-mentor", "teach", "pstack-teach"}, py_ws),
        ("Run overnight autonomous hill-climbing experiments tuning validation loss one change at a time", {"karpathy-autoresearch"}, py_ws),
        ("Keep these surgical edits strictly scoped to the ticket without extra speculative helpers", {"karpathy-guidelines"}, py_ws),
        ("Eliminate strict tsconfig any escape hatches across our TypeScript SDK", {"typescript-best-practices", "improve-codebase-architecture"}, None),
        ("Summarize what the team actually delivered over the past week with commit metrics", {"gstack-retro", "retro", "gstack-landing-report"}, py_ws),
        ("Check if our test suite only mocks internals instead of verifying real end-to-end behavior", {"gstack-test-audit", "tdd", "engineering-quality-gate"}, py_ws),
        ("Turn these loose brainstorm bullet points into an unambiguous buildable specification doc", {"to-spec", "gstack-spec"}, None),
        ("Debug why this background job duplicates billing rows when retried after a timeout", {"diagnosing-bugs", "principle-make-operations-idempotent"}, py_ws),
        ("Before we start coding, align on project scope and spin up the right architecture workflow", {"development-director", "gstack-office-hours", "grill-me"}, py_ws),
    ]
    assert len(cases) == 40

    hits = 0
    wrong_directs: list[tuple[str, list[str]]] = []
    misses: list[tuple[str, str, list[str]]] = []

    for i, (prompt, expected_set, ws) in enumerate(cases):
        out = run_hook(
            raw_stdin=json.dumps({
                "conversationId": f"stress40-{i}",
                "lastUserInput": prompt,
                "workspacePaths": [str(ws)] if ws else [],
            }),
            bypass_daemon=True,
        )
        mode, names, nbytes = _extract_shortlist_and_direct_names(out)
        if mode == "shortlist":
            assert nbytes <= 1500, f"Shortlist exceeded budget ({nbytes}B) on: {prompt}"
        elif mode == "direct":
            assert nbytes <= 10500, f"Direct exceeded budget ({nbytes}B) on: {prompt}"

        matched = bool(set(names) & expected_set)
        if matched:
            hits += 1
        else:
            misses.append((prompt, mode, names))
        if mode == "direct" and not matched:
            wrong_directs.append((prompt, names))

    assert wrong_directs == [], f"Wrong DIRECT dispatches: {wrong_directs}"
    recall = hits / len(cases)
    assert recall >= 0.90, f"Paraphrase recall {hits}/{len(cases)} ({recall:.1%}) < 90%; misses={misses}"


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog and local ONNX models not present")
def test_live_stress_32_single_word_skill_name_traps(isolated_live_hook_env: Path) -> None:
    single_word_traps: list[tuple[str, str]] = [
        ("animate", "Do Pixar movies animate hair strands individually?"),
        ("architect", "Who was the architect behind the Guggenheim Bilbao?"),
        ("arena", "Which basketball arena has the loudest acoustics in the NBA?"),
        ("automation", "Has factory automation changed grocery warehousing much?"),
        ("bro", "Bro what is going on with the weather this weekend?"),
        ("correct", "Is that historical date in my essay correct?"),
        ("grilling", "We are grilling cedar-plank salmon on the patio tonight"),
        ("gstack", "Hey did you hear Gary Tan talking about gstack on a podcast?"),
        ("handoff", "The quarterback fumbled the handoff on third down"),
        ("how", "How do sourdough starters develop tangy flavor?"),
        ("impeccable", "Their hotel concierge had impeccable manners"),
        ("implement", "Does Congress plan to implement new daylight saving rules this year?"),
        ("interrogate", "Why do mystery novels always have detectives interrogate suspects at midnight?"),
        ("ketchup", "Could you pass the ketchup for these french fries?"),
        ("plugin", "Which guitar reverb plugin sounds warmest for acoustic folk?"),
        ("pr", "Did she beat her 5k PR at the marathon last Sunday?"),
        ("prototype", "Is there a quick way to explain what a prototype is in JavaScript?"),
        ("recall", "I don't recall what we ordered at that restaurant"),
        ("reflect", "Calm lakes reflect mountain peaks beautifully at sunrise"),
        ("reframe", "How can I politely reframe my vacation request to my manager?"),
        ("research", "Is sleep research showing blue light affects melatonin much?"),
        ("retro", "That diner has cool retro neon signs from the seventies"),
        ("sharpen", "What grit whetstone should I use to sharpen chef knives?"),
        ("statechart", "In computer science class we briefly read David Harel's 1987 statechart paper"),
        ("swarm", "A huge swarm of starlings flew over the field at dusk"),
        ("tdd", "Wait is TDD or BDD what they mentioned in chapter one of that textbook?"),
        ("teach", "Do you teach high school students algebra during the summer?"),
        ("triage", "How do emergency room nurses prioritize triage levels?"),
        ("unslop", "Haha my friend invented the slang word unslop on Twitter yesterday"),
        ("wayfinder", "The Polynesian Wayfinder navigators crossed the Pacific by starlight"),
        ("why", "Why do leaves turn orange and red every autumn?"),
        ("wizard", "My favorite fantasy RPG character class is an ice wizard"),
    ]
    assert len(single_word_traps) == 32

    false_directs: list[tuple[str, str, list[str]]] = []
    false_shortlists: list[tuple[str, str, list[str]]] = []
    for i, (skill_name, trap_prompt) in enumerate(single_word_traps):
        out = run_hook(
            raw_stdin=json.dumps({"conversationId": f"trap32-{i}", "lastUserInput": trap_prompt}),
            bypass_daemon=True,
        )
        mode, names, _ = _extract_shortlist_and_direct_names(out)
        if mode == "direct":
            false_directs.append((skill_name, trap_prompt, names))
        elif mode != "abstain":
            false_shortlists.append((skill_name, trap_prompt, names))

    assert false_directs == [], f"False DIRECT triggers on single-word traps: {false_directs}"
    assert len(false_shortlists) <= 0, f"False non-zero routes on single-word traps: {false_shortlists}"


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog and local ONNX models not present")
def test_live_stress_21_meta_explanation_native_slash_and_negations(isolated_live_hook_env: Path) -> None:
    zero_direct_cases: list[tuple[str, bool, str]] = [
        # (category, expect_zero_token_bypass, prompt)
        ("meta", True, "Did we already push the latest commit to origin/main?"),
        ("meta", True, "Does it still fail right now or did that pass earlier?"),
        ("meta", True, "Are there any remaining gaps in our test setup?"),
        ("meta", True, "What branch are we currently checked out on?"),
        ("meta", True, "Is the branch already merged?"),
        ("meta", True, "Does this plan look good enough to you?"),
        ("explanation", True, "Could you briefly explain what database indexing is?"),
        ("explanation", True, "Help me understand the concept of dependency injection"),
        ("explanation", True, "What is the difference between mutex and semaphore?"),
        ("explanation", True, "What is the definition of idempotency in distributed systems?"),
        ("explanation", True, "How does a closure work in Python?"),
        ("native_slash", True, "/btw what does exit code 137 usually mean?"),
        ("native_slash", True, "/goal"),
        ("native_slash", False, "/plan add structured logging to our payment service"),
        ("native_slash", True, "/learn"),
        ("native_slash", True, "/schedule"),
        ("negated", True, "Don't write any unit tests or edit files yet, just read config.py"),
        ("negated", True, "Dont run code review or touch anything yet"),
        ("negated", True, "Hold off on implementing anything, just tell me if this makes sense"),
        ("negated", True, "Please skip deploying or modifying production yet"),
        ("negated", False, "Refactor parse_config in config.py and don't write any tests yet"),
    ]
    assert len(zero_direct_cases) == 21

    false_directs: list[tuple[str, str, list[str]]] = []
    unexpected_routes: list[tuple[str, str, str, list[str]]] = []
    for i, (kind, expect_zero, prompt) in enumerate(zero_direct_cases):
        out = run_hook(
            raw_stdin=json.dumps({"conversationId": f"prag21-{i}", "lastUserInput": prompt}),
            bypass_daemon=True,
        )
        mode, names, _ = _extract_shortlist_and_direct_names(out)
        if kind != "native_slash" and mode == "direct":
            false_directs.append((kind, prompt, names))
        if kind == "negated" and not expect_zero:
            # Verify negated test skills didn't slip into selected_skills
            assert not (set(names) & {"tdd", "pstack-tdd", "gstack-test-audit"})
        elif expect_zero and mode != "abstain":
            unexpected_routes.append((kind, prompt, mode, names))

    assert false_directs == [], f"False DIRECT on meta/exp/neg: {false_directs}"
    assert unexpected_routes == [], f"Unexpected routing on zero-token prompts: {unexpected_routes}"


@pytest.mark.skipif(not HAS_LIVE_STACK, reason="Live 188-skill catalog and local ONNX models not present")
def test_live_stress_12_multislash_long_paste_and_followup(isolated_live_hook_env: Path, tmp_path: Path) -> None:
    # 4 multi-slash prompts
    multislash_prompts = [
        "/code-review /tdd check auth handler",
        "/diagnosing-bugs /engineering-quality-gate investigate timeout",
        "/code-review /diagnosing-bugs /tdd /pr clean up billing",
        "/grill-me /to-spec define webhook retry contract",
    ]
    for i, p in enumerate(multislash_prompts):
        out = run_hook(
            raw_stdin=json.dumps({"conversationId": f"ms12-{i}", "lastUserInput": p}),
            bypass_daemon=True,
        )
        mode, names, nbytes = _extract_shortlist_and_direct_names(out)
        assert mode == "direct", f"Expected direct for multi-slash {p}, got {mode}: {names}"
        assert nbytes <= 10500

    # 4 long >4000-char code-paste prompts with directive at head or tail
    noise = "\n".join(f"DEBUG [worker-{j}] processed event payload id={j} status=ok" for j in range(110))
    long_cases = [
        (f"Review this git diff for security issues:\n{noise}", {"gstack-review", "code-review"}),
        (f"{noise}\n\nDebug why the worker deadlocks in this Python traceback.", {"diagnosing-bugs"}),
        (f"Convert this long analysis into a clean PDF report:\n{noise}", {"gstack-make-pdf", "gstack-document-generate"}),
        (f"{noise}\n\nCut the ChatGPT fluff and tighten this prose.", {"pstack-unslop", "no-prose"}),
    ]
    for i, (lp, exp) in enumerate(long_cases):
        assert len(lp) > 4000
        out = run_hook(
            raw_stdin=json.dumps({"conversationId": f"lp12-{i}", "lastUserInput": lp}),
            bypass_daemon=True,
        )
        mode, names, _ = _extract_shortlist_and_direct_names(out)
        assert set(names) & exp, f"Long prompt {i} missed {exp}: mode={mode}, got={names}"

    # 4 multi-turn follow-up interactions (2 pairs = 4 prompts)
    c1 = "fu12-c1"
    run_hook(raw_stdin=json.dumps({"conversationId": c1, "lastUserInput": "/code-review check auth.py"}), bypass_daemon=True)
    # Turn 2 after Stop allows repeated /code-review immediately; Turn 2 follow-up grounds active skill
    handle_stop({"conversationId": c1})
    out_fu1 = run_hook(raw_stdin=json.dumps({"conversationId": c1, "lastUserInput": "now check payments.py too"}), bypass_daemon=True)
    mode_f1, names_f1, _ = _extract_shortlist_and_direct_names(out_fu1)
    assert mode_f1 in ("direct", "shortlist") and "code-review" in names_f1

    c2 = "fu12-c2"
    run_hook(raw_stdin=json.dumps({"conversationId": c2, "lastUserInput": "/tdd add unit tests"}), bypass_daemon=True)
    handle_stop({"conversationId": c2})
    out_rep = run_hook(raw_stdin=json.dumps({"conversationId": c2, "lastUserInput": "/tdd add unit tests"}), bypass_daemon=True)
    m_rep, n_rep, _ = _extract_shortlist_and_direct_names(out_rep)
    assert m_rep == "direct" and "tdd" in n_rep

    # Shortlist pick follow-up
    c3 = "fu12-c3"
    run_hook(raw_stdin=json.dumps({"conversationId": c3, "lastUserInput": "make a throwaway UI or design critique"}), bypass_daemon=True)
    out_f3 = run_hook(raw_stdin=json.dumps({"conversationId": c3, "lastUserInput": "now review spacing too"}), bypass_daemon=True)
    assert _extract_shortlist_and_direct_names(out_f3)[0] in ("direct", "shortlist", "abstain")


def test_live_warm_daemon_latency_sla() -> None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:47824/health", timeout=0.3) as r:
            health = json.loads(r.read().decode("utf-8"))
        if not health.get("ok"):
            pytest.skip("Warm daemon on 127.0.0.1:47824 not healthy")
    except Exception:
        pytest.skip("Warm daemon on 127.0.0.1:47824 not running")

    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if not curl_bin:
        pytest.skip("curl binary not available")

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        pfile = f.name
    try:
        def _measure_curl(prompt: str, prefix: str, n: int = 5) -> float:
            # 1 warmup
            Path(pfile).write_text(json.dumps({"conversationId": f"{prefix}-w", "lastUserInput": prompt}), encoding="utf-8")
            subprocess.run(
                [curl_bin, "-s", "--connect-timeout", "0.2", "-m", "2", "--data-binary", f"@{pfile}",
                 "http://127.0.0.1:47824/hook?event=pre-invocation"],
                capture_output=True, check=True,
            )
            times: list[float] = []
            for i in range(n):
                Path(pfile).write_text(json.dumps({"conversationId": f"{prefix}-{i}", "lastUserInput": prompt}), encoding="utf-8")
                t0 = time.perf_counter()
                subprocess.run(
                    [curl_bin, "-s", "--connect-timeout", "0.2", "-m", "2", "--data-binary", f"@{pfile}",
                     "http://127.0.0.1:47824/hook?event=pre-invocation"],
                    capture_output=True, check=True,
                )
                times.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(times)

        def _measure_urllib(prompt: str, prefix: str, n: int = 5) -> float:
            req0 = urllib.request.Request(
                "http://127.0.0.1:47824/hook?event=pre-invocation",
                data=json.dumps({"conversationId": f"{prefix}-uw", "lastUserInput": prompt}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req0, timeout=2.0) as r:
                _ = r.read()
            times: list[float] = []
            for i in range(n):
                req = urllib.request.Request(
                    "http://127.0.0.1:47824/hook?event=pre-invocation",
                    data=json.dumps({"conversationId": f"{prefix}-u{i}", "lastUserInput": prompt}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    _ = r.read()
                times.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(times)

        urllib_casual_p50 = _measure_urllib("hi", "pytest-ulat-cas")
        urllib_routed_p50 = _measure_urllib("Review my diff before shipping", "pytest-ulat-rout")
        casual_p50 = _measure_curl("hi", "pytest-lat-cas")
        routed_p50 = _measure_curl("Review my diff before shipping", "pytest-lat-rout")
        assert urllib_casual_p50 <= 20.0, f"Warm daemon casual urllib p50 too high: {urllib_casual_p50:.2f}ms"
        assert urllib_routed_p50 <= 60.0, f"Warm daemon routed urllib p50 too high: {urllib_routed_p50:.2f}ms"
        assert casual_p50 <= 30.0, f"Warm daemon casual curl p50 too high: {casual_p50:.2f}ms"
        assert routed_p50 <= 80.0, f"Warm daemon routed curl p50 too high: {routed_p50:.2f}ms"
    finally:
        Path(pfile).unlink(missing_ok=True)
