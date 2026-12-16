"""TDD tests for Catalog-Driven Soft BM25F Rescue Gate, query expansion, trigger indexing, lazy local semantics, and 40-prompt blind eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
import types
from typing import Dict, Optional
import urllib.request
import pytest

from taxonomy.antigravity_hook import run_hook
from taxonomy.bm25 import BM25Index
from taxonomy.gate import CompoundGate
import taxonomy.hook as hook_mod
from taxonomy.indexer import SkillIndexer
from taxonomy.models import SkillMetadata
from taxonomy.query_expansion import expand_dev_query
from taxonomy.resolver import (
    SOFT_RESCUE_MIN_SCORE_LARGE,
    STOP_WORDS,
    SkillResolver,
    normalize_stem,
    tokenize_code_aware,
)
from taxonomy.schema import extract_trigger_text, parse_skill_markdown
from taxonomy.semantic_gate import (
    LocalEmbeddingSemanticProvider,
    SkillSemanticProvider,
    _is_loopback_url,
    create_local_semantic_provider,
)
from taxonomy.taste import TasteProfile


def _write_skill(
    root: Path,
    folder: str,
    name: str,
    desc: str,
    body: str = "Detailed workflow guidance.",
    category: str = "engineering.workflow",
    tags: list[str] | None = None,
    priority: int = 75,
    provenance: str = "custom",
) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    tag_str = ", ".join(tags or [name])
    skill_md = d / "SKILL.md"
    skill_md.write_text(
        f"---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        f"category: {category}\n"
        f"tags: [{tag_str}]\n"
        f"status: active\n"
        f"priority: {priority}\n"
        f"provenance: {provenance}\n"
        f"---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_md


def _build_synthetic_custom_pack(skills_dir: Path, filler_count: int = 26) -> None:
    _write_skill(
        skills_dir,
        "terraform-drift-audit",
        "terraform-drift-audit",
        "Inspect workspace drift, state-lock checksums, and out-of-band cloud mutations.",
        body="## When to Use\nCall this before apply runs when state-lock drift is suspected.\n",
        tags=["drift", "state-lock", "iac", "ledger", "buckets"],
        priority=80,
    )
    _write_skill(
        skills_dir,
        "stripe-webhook-replay",
        "stripe-webhook-replay",
        "Replay missed Stripe billing events and reconcile invoice deliveries cleanly.",
        body="Use when recovering missed billing deliveries or reconciling Stripe event keys.\n",
        tags=["stripe", "billing", "events", "deliveries"],
        priority=80,
    )
    _write_skill(
        skills_dir,
        "figma-token-sync",
        "figma-token-sync",
        "Sync updated Figma palette variables and typographic scale styles cleanly.",
        body="Use this skill when syncing Figma variable collections cleanly.\n",
        category="frontend.engineering",
        tags=["figma", "palette", "variables", "typographic"],
        priority=78,
    )
    _write_skill(
        skills_dir,
        "gstack-freeze",
        "gstack-freeze",
        "Restrict file edits to a workspace directory boundary for drift safety.",
        tags=["freeze", "drift", "edits", "boundary"],
        priority=85,
        provenance="gstack",
    )
    _write_skill(
        skills_dir,
        "principle-immutable-events",
        "principle-immutable-events",
        "Keep billing event records append-only across deliveries.",
        category="engineering.principle",
        tags=["billing", "events", "deliveries"],
        priority=85,
        provenance="pstack",
    )
    _write_skill(
        skills_dir,
        "rare-ledger-singleton",
        "rare-ledger-singleton",
        "Isolated specialty helper mentioning zzzuniquecodesnippet.",
        tags=["zzzuniquecodesnippet", "ledger"],
        priority=95,
    )
    for i in range(filler_count):
        _write_skill(
            skills_dir,
            f"pad-util-{i:02d}",
            f"pad-util-{i:02d}",
            f"Unrelated maintenance helper {i} for workspace chores.",
            tags=[f"pad{i}"],
            priority=45,
        )


def _parse_hook_dispatched_skills(msg: str) -> tuple[str, list[str], list[str]]:
    """Parse exact skill names from antigravity_hook XML output without substring false positives."""
    if 'mode="direct"' in msg:
        active = re.findall(r"^###\s+Active Skill:\s*`([^`]+)`", msg, re.MULTILINE)
        runners = re.findall(r"^-\s+\*\*([^*]+)\*\*\s+\[", msg, re.MULTILINE)
        return "direct", active, active + runners
    if "<taxonomy-shortlist" in msg:
        items = re.findall(r"^\d+\.\s+`([^`]+)`", msg, re.MULTILINE)
        return "shortlist", items[:1], items
    return "bypass", [], []


def test_soft_bm25_rescue_gate_promotes_unseen_pack_skills_without_gate_regex(tmp_path: Path) -> None:
    """Custom pack skills hitting default_unmatched rescue into shortlist (or direct only when >= 18 + margin >= 0.35)."""
    skills_dir = tmp_path / "skills"
    _build_synthetic_custom_pack(skills_dir, filler_count=26)

    idx = SkillIndexer([skills_dir])
    skills = idx.scan()
    assert len(skills) == 32

    gate = CompoundGate(enable_semantic_fallback=True)
    resolver = SkillResolver(
        idx,
        max_skills=3,
        taste_profile=TasteProfile(),
        enable_efficacy_bias=False,
        enable_triad=False,
        semantic_provider=None,
    )

    # 1. Moderate rescue (< 18.0): promotes into compact shortlist AND strips 1-hit non-rescue noise
    mod_prompt = "Inspect workspace iac drift"
    assert gate.evaluate(mod_prompt, record_telemetry=False).reason == "default_unmatched"
    res_mod = resolver.resolve(mod_prompt, record_telemetry=False)
    assert res_mod.gate.should_route is True
    assert "bm25_soft_rescue" in res_mod.gate.reason
    assert res_mod.dispatch_mode == "shortlist"
    assert res_mod.selected_skills[0].name == "terraform-drift-audit"

    # 2. High-score + wide-margin rescue (>= 18.0 and rel_margin >= 0.35): promotes to direct;
    #    1-hit 'rare-ledger-singleton' (zzzuniquecodesnippet + ledger?) must stay excluded when hits < 2
    strong_prompt = "Check the drift on our state-lock ledger and buckets zzzuniquecodesnippet"
    assert gate.evaluate("Check the drift on our state-lock ledger and buckets", record_telemetry=False).reason == "default_unmatched"
    res_drift = resolver.resolve("Check the drift on our state-lock ledger and buckets", record_telemetry=False)
    assert res_drift.gate.should_route is True
    assert "bm25_soft_rescue" in res_drift.gate.reason
    assert res_drift.dispatch_mode == "direct"
    assert res_drift.selected_skills[0].name == "terraform-drift-audit"
    assert "rare-ledger-singleton" not in res_drift.skill_scores
    assert "gstack-freeze" not in res_drift.skill_scores

    billing_prompt = "Recover Stripe billing deliveries and reconcile charge events"
    assert gate.evaluate(billing_prompt, record_telemetry=False).reason == "default_unmatched"
    res_billing = resolver.resolve(billing_prompt, record_telemetry=False)
    assert res_billing.gate.should_route is True
    assert "bm25_soft_rescue" in res_billing.gate.reason
    assert res_billing.selected_skills[0].name == "stripe-webhook-replay"
    assert "principle-immutable-events" not in res_billing.skill_scores

    # 3. Small catalog (N <= 27) rescued from default_unmatched still requires >= 18.0 for DIRECT
    small_dir = tmp_path / "small_skills"
    _build_synthetic_custom_pack(small_dir, filler_count=5)
    idx_small = SkillIndexer([small_dir])
    assert len(idx_small.scan()) == 11
    res_small = SkillResolver(
        idx_small,
        max_skills=3,
        taste_profile=TasteProfile(),
        enable_efficacy_bias=False,
        enable_triad=False,
        semantic_provider=None,
    ).resolve(mod_prompt, record_telemetry=False)
    assert "bm25_soft_rescue" in res_small.gate.reason
    assert res_small.dispatch_mode == "shortlist"

    # 4. Explicit vetoes and single-hit casual noise still abstain cleanly with 0 routed skills
    for casual_or_veto in (
        "Hello",
        "Explain how Terraform works",
        "Fix the typo in main.tf",
        "Random drift note",
    ):
        res_skip = resolver.resolve(casual_or_veto, record_telemetry=False)
        assert res_skip.abstained is True
        assert res_skip.selected_skills == []
        assert "gate_bypassed" in (res_skip.abstention_reason or "")


def test_trigger_text_extraction_and_bm25f_field_scoring(tmp_path: Path) -> None:
    """extract_trigger_text captures positive sections & cues while skipping comments, code, negative clauses, and stub prose."""
    md_body = (
        "<!-- HTML trigger comment ignore-me-token -->\n"
        "# Custom Skill\n\n"
        "Audit billing ledgers before releases.\n\n"
        "Generic intro prose without explicit trigger cue words should not inflate stub fixtures.\n\n"
        "Do not use when handling do-not-use-when-secret-token scenarios.\n\n"
        "```bash\n"
        "# use when hidden-code-block-token\n"
        "```\n\n"
        "Voice triggers: reconcile invoices, quarterly ledger sweep.\n\n"
        "## When to Use\n"
        "Run before quarterly invoice reconciliation or ledger auditing.\n\n"
        "## When NOT to Use\n"
        "Use when testing forbidden-negative-heading-token budgets.\n"
    )
    desc = "Audit billing ledgers before releases."
    extracted = extract_trigger_text(md_body, description=desc)

    assert "quarterly invoice reconciliation" in extracted
    assert "reconcile invoices" in extracted
    assert "ignore-me-token" not in extracted
    assert "do-not-use-when-secret-token" not in extracted
    assert "hidden-code-block-token" not in extracted
    assert "forbidden-negative-heading-token" not in extracted
    assert "stub fixtures" not in extracted
    assert extracted.lower().count("audit billing ledgers before releases.") == 0

    skill_md = _write_skill(
        tmp_path,
        "ledger-sweep",
        "ledger-sweep",
        desc,
        body=md_body,
        tags=["ledger"],
    )
    parsed = parse_skill_markdown(skill_md, tmp_path)
    assert parsed is not None
    assert "quarterly invoice reconciliation" in parsed.trigger_text
    assert "trigger_text" not in parsed.to_summary()
    assert parsed.to_dict()["trigger_text"] == parsed.trigger_text

    bm = BM25Index()
    filler = SkillMetadata(name="other-skill", description="Other utility", category="general", tags=["other"])
    bm.build([parsed, filler])
    pw, ps = tokenize_code_aware("quarterly invoice reconciliation")
    sc, hits = bm.score_query(pw, ps, "quarterly invoice reconciliation")
    assert sc.get("ledger-sweep", 0.0) > sc.get("other-skill", 0.0)
    assert hits.get("ledger-sweep", 0) >= 2


def test_query_expansion_and_stemmer_fixes() -> None:
    """Stemmer protects comments, 'will' is a stopword, and query expansion has 0 false hits across benchmark negatives."""
    assert normalize_stem("comments") == "comment"
    assert normalize_stem("comment") == "comment"
    assert "will" in STOP_WORDS

    benchmarks_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    for fn in ("labeled_routing_dataset.json", "near_duplicate_dataset.json"):
        for row in json.loads((benchmarks_dir / fn).read_text(encoding="utf-8")):
            if row.get("expected_gate", True):
                continue
            low = row["prompt"].lower()
            pw, ps = tokenize_code_aware(row["prompt"])
            ew, es = expand_dev_query(low, pw, ps, stemmer=normalize_stem)
            assert ew == set() and es == set(), f"False idiom expansion on {fn}:{row['id']} ({row['prompt']!r}): {ew}"

    expectations = [
        ("/compact", {"handoff", "session"}),
        ("summarize so I can continue in a brand new chat", {"handoff", "session"}),
        ("will changing Users table break downstream services?", {"blast-radius", "callers"}),
        ("this copy is too wordy and needs trimming", {"no-prose", "prose", "concise"}),
        ("strip out obvious redundant inline comments", {"no-comments", "comment"}),
        ("catch me up on what changed recently", {"ketchup", "retro", "catch", "recap"}),
        ("break this PRD down into tickets", {"spec", "tickets"}),
    ]
    for prompt, required_words in expectations:
        pw, ps = tokenize_code_aware(prompt)
        ew, _ = expand_dev_query(prompt.lower(), pw, ps, stemmer=normalize_stem)
        all_words = pw | ew
        assert required_words.issubset(all_words), f"Missing {required_words - all_words} for {prompt!r}"


def test_optional_lazy_semantic_provider_and_local_backends(tmp_path: Path, monkeypatch) -> None:
    """Optional SkillSemanticProvider wakes lazily only after BM25F rescue misses, never in CompoundGate, and fails open."""
    monkeypatch.delenv("TAXONOMY_SEMANTIC_BACKEND", raising=False)
    assert create_local_semantic_provider() is None
    assert _is_loopback_url("http://127.0.0.1:11434") is True
    assert _is_loopback_url("http://localhost:11434") is True
    assert _is_loopback_url("https://api.example.com") is False
    assert _is_loopback_url("http://user@127.0.0.1:11434") is False

    # 1. Direct test of LocalEmbeddingSemanticProvider with stub fastembed backend + embedding cache
    class _FakeTextEmbedding:
        def __init__(self, model_name: str):
            self.model_name = model_name
            self.embed_calls = 0

        def embed(self, texts: list[str]):
            self.embed_calls += 1
            out = []
            for t in texts:
                if "settlement" in t.lower() or "stripe" in t.lower():
                    out.append([1.0, 0.0])
                else:
                    out.append([0.0, 1.0])
            return out

    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)
    local_fe = LocalEmbeddingSemanticProvider(backend="fastembed")
    fe_scores_1 = local_fe.score_texts("Align settlement ledgers", {"a": "Stripe billing", "b": "UI motion"}, catalog_hash="h1")
    fe_scores_2 = local_fe.score_texts("Retry settlement ledgers", {"a": "Stripe billing", "b": "UI motion"}, catalog_hash="h1")
    assert fe_scores_1["a"] == 1.0 and "b" not in fe_scores_1
    assert fe_scores_2["a"] == 1.0
    assert local_fe._backend_obj.embed_calls == 3  # 1 prompt + 1 candidate batch + 1 second prompt (candidates cached!)

    # 2. Direct test of LocalEmbeddingSemanticProvider loopback Ollama batch endpoint + short-circuit fail-open
    class _FakeHttpResp:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=2.0):
        body = json.loads(req.data.decode("utf-8"))
        inputs = body["input"]
        return _FakeHttpResp({
            "embeddings": [
                [0.8, 0.6] if "query" in item else [0.0, 0.0]
                for item in inputs
            ]
        })

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    local_ol = LocalEmbeddingSemanticProvider(backend="ollama", ollama_url="http://127.0.0.1:11434")
    ol_scores = local_ol.score_texts("settlement query", {"target": "settlement worker"}, catalog_hash="h2")
    assert ol_scores == {}
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=2.0: _FakeHttpResp({"embeddings": [[1.0, 0.0] for _ in json.loads(req.data.decode("utf-8"))["input"]]}),
    )
    ol_scores_ok = local_ol.score_texts("settlement query", {"target": "settlement worker"}, catalog_hash="h2")
    assert ol_scores_ok == {"target": 1.0}

    # Short-circuit offline Ollama cleanly
    attempts = {"n": 0}

    def _offline_urlopen(req, timeout=2.0):
        attempts["n"] += 1
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _offline_urlopen)
    assert local_ol._embed_via_ollama_batch(["p1", "p2", "p3", "p4", "p5"]) == [None] * 5
    assert attempts["n"] == 3  # 1 batch /api/embed attempt + 2 consecutive /api/embeddings failures -> short-circuits!

    # 3. Resolver integration: never called on vetoes/BM25 rescue/ordinary misses; caps to shortlist; config hash updates
    skills_dir = tmp_path / "skills"
    _build_synthetic_custom_pack(skills_dir)
    idx = SkillIndexer([skills_dir])
    idx.scan()

    class MockSkillSemanticProvider:
        def __init__(self, should_raise: bool = False):
            self.calls = 0
            self.should_raise = should_raise
            self.last_candidates: Dict[str, str] = {}

        def score_texts(
            self,
            prompt: str,
            candidates: Dict[str, str],
            catalog_hash: Optional[str] = None,
        ) -> Dict[str, float]:
            self.calls += 1
            self.last_candidates = dict(candidates)
            if self.should_raise:
                raise RuntimeError("simulated provider outage")
            return {"stripe-webhook-replay": 0.99}

    provider = MockSkillSemanticProvider()
    assert isinstance(provider, SkillSemanticProvider)
    pure_resolver = SkillResolver(idx, max_skills=3, taste_profile=TasteProfile(), enable_efficacy_bias=False, enable_triad=False, semantic_provider=None)
    resolver = SkillResolver(idx, max_skills=3, taste_profile=TasteProfile(), enable_efficacy_bias=False, enable_triad=False, semantic_provider=provider)
    assert pure_resolver.compute_config_hash() != resolver.compute_config_hash()

    # Casual & educational vetoes never call provider
    assert resolver.resolve("Goodbye!", record_telemetry=False).abstained is True
    assert resolver.resolve("Explain how billing works", record_telemetry=False).abstained is True
    # Action verb with zero lexical match already routed by gate should abstain as no_matching_skills without semantic rescue
    assert resolver.resolve("Optimize quantum entanglement flux", record_telemetry=False).abstained is True
    # Strong BM25F soft rescue resolves without waking provider
    res_bm25 = resolver.resolve("Check the drift on our state-lock ledger and buckets", record_telemetry=False)
    assert "bm25_soft_rescue" in res_bm25.gate.reason
    assert provider.calls == 0

    # Unmatched query wakes lazy provider once, caps to shortlist, resets stale taste, and excludes opt-in skills
    res_sem = resolver.resolve("Reconcile delayed subscription settlement ledgers", record_telemetry=False)
    assert provider.calls == 1
    assert res_sem.gate.should_route is True
    assert "semantic_provider_rescue" in res_sem.gate.reason
    assert res_sem.dispatch_mode == "shortlist"
    assert res_sem.taste_profile_source is None
    assert res_sem.selected_skills[0].name == "stripe-webhook-replay"
    assert "gstack-freeze" not in provider.last_candidates
    assert "principle-immutable-events" not in provider.last_candidates

    # Broken provider fails open cleanly
    broken_resolver = SkillResolver(
        idx,
        max_skills=3,
        taste_profile=TasteProfile(),
        enable_efficacy_bias=False,
        enable_triad=False,
        semantic_provider=MockSkillSemanticProvider(should_raise=True),
    )
    res_broken = broken_resolver.resolve("Reconcile delayed subscription settlement ledgers", record_telemetry=False)
    assert res_broken.abstained is True
    assert res_broken.selected_skills == []


def test_live_unseen_natural_english_blind_eval_40_prompts(tmp_path: Path, monkeypatch) -> None:
    """Permanent non-overlapping 40-prompt unseen natural-English + trap + casual blind eval across the live 188-skill catalog."""
    pool_dir = Path.home() / ".gemini" / "taxonomy" / "pool"
    if not (pool_dir / "gstack" / "skills").is_dir() or not (pool_dir / "pstack" / "skills").is_dir():
        pytest.skip("Live 2-tier stack pool not installed on this runner")

    assert SOFT_RESCUE_MIN_SCORE_LARGE >= 10.5
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(tmp_path / "hook_state.json"))

    py_be = tmp_path / "py_be"
    py_be.mkdir()
    (py_be / "pyproject.toml").write_text("[project]\nname='api'\ndependencies=['fastapi','pytest','sqlalchemy']\n", encoding="utf-8")

    py_ci = tmp_path / "py_ci"
    py_ci.mkdir()
    (py_ci / "pyproject.toml").write_text("[project]\nname='api'\n", encoding="utf-8")
    (py_ci / ".github" / "workflows").mkdir(parents=True)
    (py_ci / ".github" / "workflows" / "ci.yml").write_text("on: [push]\n", encoding="utf-8")

    web_app = tmp_path / "web_app"
    web_app.mkdir()
    (web_app / "package.json").write_text(
        json.dumps({"dependencies": {"next": "14.2.0", "react": "18.3.0", "tailwindcss": "3.4.0"}}),
        encoding="utf-8",
    )

    ios_app = tmp_path / "ios_app"
    ios_app.mkdir()
    (ios_app / "Package.swift").write_text("// swift-tools-version:5.9\n", encoding="utf-8")

    dev_cases = [
        ("turn this markdown analysis into a formatted PDF with clean typography and charts", py_be, ("gstack-make-pdf",)),
        ("break this PRD down into small ordered engineering tickets", py_be, ("to-tickets",)),
        ("SwiftUI app crashes on iOS simulator when tapping checkout", ios_app, ("gstack-ios-qa", "gstack-ios-fix")),
        ("strip out obvious redundant inline comments from this file", py_be, ("no-comments",)),
        ("catch me up on what changed in this repo recently", py_be, ("ketchup", "gstack-retro")),
        ("summarize everything so I can continue in a brand new chat", py_be, ("handoff", "gstack-context-save")),
        ("/compact", py_be, ("handoff",)),
        ("will changing the User table schema break downstream services?", py_be, ("blast-radius",)),
        ("remove the marketing fluff and wordy filler from this landing copy", web_app, ("pstack-unslop", "no-prose", "unslop")),
        ("Why does the OAuth callback fail with 401 on 127.0.0.1:8080?", web_app, ("gstack-qa", "gstack-browse", "diagnosing-bugs", "gstack-digital-twin")),
        ("Design a reproducible ML training hillclimb loop with program.md and metrics logs", py_be, ("karpathy-autoresearch",)),
        ("Poke holes in this startup MVP architecture before writing code", py_be, ("grill-me", "gstack-office-hours", "development-director")),
        ("Draft a clean pull request summary for my committed branch changes", py_be, ("pr",)),
        ("Inspect our branch diff for race conditions and missing null guards", py_be, ("code-review", "gstack-review", "gstack-diff-review")),
        ("Track down this intermittent deadlock in our Postgres job consumer", py_be, ("diagnosing-bugs", "gstack-investigate", "postgres-optimizer")),
        ("Build a quick throwaway state machine mockup to validate this checkout wizard", web_app, ("prototype",)),
        ("Drive the refund webhook handler with red-green-refactor unit specs", py_be, ("tdd",)),
        ("Turn our discovery interview notes into an engineering specification doc", py_be, ("to-spec", "gstack-office-hours", "gstack-autoplan")),
        ("Why is our GitHub Actions ci.yml build taking 18 minutes on runners?", py_ci, ("gstack-ci-audit",)),
        ("Clean up this templated purple-glow SaaS dashboard so it looks custom built", web_app, ("unslop", "impeccable", "design-taste-frontend")),
        ("Create a recurring morning automation schedule to triage stale PRs", py_be, ("automation",)),
        ("Verify these before-and-after latency benchmark claims for my release PR", py_be, ("benchmark-checklist", "gstack-benchmark", "gstack-landing-report")),
        ("Sync our changelog and API reference docs after tagging release v2.4", py_ci, ("gstack-document-release",)),
        ("Put together a weekly team retro summarizing everything merged since Monday", py_be, ("gstack-retro", "retro")),
        ("Tune spring animations and transition choreography on this slide-over drawer", web_app, ("animate", "emil-design-eng", "review-animations")),
        ("Explain the architectural trade-offs before we delete our legacy auth middleware", py_be, ("blast-radius", "how", "code-mentor", "adr", "gstack-plan-eng-review")),
    ]
    trap_cases = [
        ("Sort the alphabetically ordered imports inside models/user.py", py_be, ("gstack-setup-browser-cookies", "gstack-ios")),
        ("Add a boolean dark_mode column to our accounts table", py_be, ("gstack-freeze", "gstack-ios")),
        ("Parse a local TSV file into JSON rows and save to disk", py_be, ("gstack-skillify", "gstack-ios")),
        ("Add pytest assertions covering edge inputs in parser.py", py_be, ("principle-", "gstack-ios")),
    ]
    casual_cases = [
        "How do I get red wine out of a white shirt?",
        "Summarize the plot of Dune in three bullets",
        "Review my grocery budget for next month",
        "Write a cover letter for a product manager job",
        "Help me draft a wedding toast for my best friend",
        "Plan a 5-day trip to Tokyo with great ramen spots",
        "Compare MacBook Air vs Dell XPS for college",
        "When does the autumn equinox happen in the southern hemisphere?",
        "Recommend three beginner houseplants for low-light apartments",
        "Draft a polite message rescheduling my dentist appointment",
    ]
    assert len(dev_cases) + len(trap_cases) + len(casual_cases) == 40

    prev_idx, prev_res, prev_key = hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY
    try:
        hook_mod.init_dispatcher(max_skills=3)
        dev_hits = 0
        wrong_directs = 0
        max_tokens = 0.0

        for i, (prompt, ws, targets) in enumerate(dev_cases, 1):
            out = json.loads(
                run_hook(
                    raw_stdin=json.dumps({
                        "conversationId": f"blind-dev-{i}",
                        "lastUserInput": prompt,
                        "workspacePaths": [str(ws)],
                    })
                )
            )
            steps = out.get("injectSteps", [])
            msg = steps[0]["systemMessage"]["systemMessage"] if steps else ""
            max_tokens = max(max_tokens, len(msg) / 4.0)
            mode, active_names, all_names = _parse_hook_dispatched_skills(msg)
            if ws is not ios_app:
                assert not any(n.startswith("gstack-ios") for n in all_names), f"Repo-aware iOS leakage on {prompt!r}"
            if ws is py_be:
                assert "gstack-ci-audit" not in all_names, f"Repo-aware CI leakage on {prompt!r}"
            if mode == "direct" and not any(t in active_names for t in targets):
                wrong_directs += 1
            if any(t in all_names for t in targets):
                dev_hits += 1

        recall = dev_hits / len(dev_cases)
        assert recall >= 0.85, f"End-to-end recall dropped below 85%: {dev_hits}/{len(dev_cases)} ({recall:.1%})"
        assert wrong_directs == 0, f"Saw {wrong_directs} wrong DIRECT dispatches across blind dev prompts"

        for i, (prompt, ws, forbidden) in enumerate(trap_cases, 1):
            out = json.loads(
                run_hook(
                    raw_stdin=json.dumps({
                        "conversationId": f"blind-trap-{i}",
                        "lastUserInput": prompt,
                        "workspacePaths": [str(ws)],
                    })
                )
            )
            steps = out.get("injectSteps", [])
            msg = steps[0]["systemMessage"]["systemMessage"] if steps else ""
            max_tokens = max(max_tokens, len(msg) / 4.0)
            mode, _active_names, all_names = _parse_hook_dispatched_skills(msg)
            assert mode != "direct", f"Wrong DIRECT on ambiguity trap {prompt!r}: {all_names}"
            for bad in forbidden:
                assert not any(bad in nm for nm in all_names), f"Forbidden skill {bad!r} leaked on trap {prompt!r}: {all_names}"

        for i, prompt in enumerate(casual_cases, 1):
            out = json.loads(
                run_hook(
                    raw_stdin=json.dumps({
                        "conversationId": f"blind-cas-{i}",
                        "lastUserInput": prompt,
                        "workspacePaths": [str(py_be)],
                    })
                )
            )
            assert out.get("injectSteps", []) == [], f"False casual trigger on {prompt!r}: {out}"

        assert max_tokens <= 2500.0, f"Routed payload exceeded 2500 tokens: {max_tokens:.1f}"
    finally:
        hook_mod._GLOBAL_INDEXER, hook_mod._GLOBAL_RESOLVER, hook_mod._GLOBAL_ROOTS_KEY = prev_idx, prev_res, prev_key
