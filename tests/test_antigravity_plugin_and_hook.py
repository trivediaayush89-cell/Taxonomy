"""Tests for Antigravity plugin root discovery, collision disambiguation, and PreInvocation hook."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from taxonomy.adapters import AntigravityHookAdapter, get_adapter
from taxonomy.antigravity_hook import run_hook
from taxonomy.indexer import SkillIndexer, load_plugin_skill_roots
from taxonomy.models import GateResult, ResolutionResult, SkillMetadata


def _write_skill(root: Path, folder: str, name: str, desc: str, body: str = "Step 1\n") -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    skill_md = d / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: {desc}\ncategory: engineering.workflow\ntags: [test]\nstatus: active\npriority: 70\n---\n\n{body}",
        encoding="utf-8",
    )
    return skill_md


def test_load_plugin_skill_roots_respects_jsonc_and_config_overrides(tmp_path: Path) -> None:
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()

    # Enabled by default with JSONC comments and trailing comma
    p_a = plugins_dir / "alpha"
    (p_a / "skills").mkdir(parents=True)
    (p_a / "plugin.json").write_text(
        '{\n  // comment\n  "name": "alpha",\n  "description": "Alpha plugin",\n}\n',
        encoding="utf-8",
    )

    # Disabled in plugin.json, but re-enabled in config.json
    p_b = plugins_dir / "beta"
    (p_b / "skills").mkdir(parents=True)
    (p_b / "plugin.json").write_text('{"name": "beta", "disabled": true}\n', encoding="utf-8")

    # Disabled via config.json override
    p_c = plugins_dir / "gamma"
    (p_c / "skills").mkdir(parents=True)
    (p_c / "plugin.json").write_text('{"name": "gamma", "disabled": false}\n', encoding="utf-8")

    # Valid plugin without skills dir -> skipped
    p_d = plugins_dir / "delta"
    p_d.mkdir()
    (p_d / "plugin.json").write_text('{"name": "delta"}\n', encoding="utf-8")

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"plugins": {"beta": {"enabled": True}, "gamma": {"enabled": False}}}),
        encoding="utf-8",
    )

    found = load_plugin_skill_roots(plugins_dir=plugins_dir, config_json_path=cfg_path)
    names = [name for name, _ in found]
    assert names == ["alpha", "beta"]


def test_skill_indexer_disambiguates_plugin_name_collisions(tmp_path: Path, monkeypatch) -> None:
    global_root = tmp_path / "global_skills"
    plugins_dir = tmp_path / "plugins"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}", encoding="utf-8")

    _write_skill(global_root, "review", "review", "Global code review skill")

    p1 = plugins_dir / "p1"
    _write_skill(p1 / "skills", "review", "review", "Plugin 1 review skill")
    (p1 / "plugin.json").write_text('{"name": "p1"}\n', encoding="utf-8")

    p2 = plugins_dir / "p2"
    _write_skill(p2 / "skills", "review", "review", "Plugin 2 review skill")
    (p2 / "plugin.json").write_text('{"name": "p2"}\n', encoding="utf-8")

    monkeypatch.setattr("taxonomy.indexer.DEFAULT_SKILL_ROOTS", [global_root, tmp_path / "agents", tmp_path / "builtin"])
    monkeypatch.setattr("taxonomy.indexer.DEFAULT_SKILLS_CONFIG_PATH", tmp_path / "missing_skills.json")

    indexer = SkillIndexer(plugins_dir=plugins_dir, config_json_path=cfg_path, pool_dir=tmp_path / "empty_pool")
    skills = indexer.scan()

    assert "review" in skills
    assert "p1:review" in skills
    assert "p2:review" in skills
    assert skills["review"].description == "Global code review skill"
    assert skills["p1:review"].description == "Plugin 1 review skill"
    assert skills["p2:review"].description == "Plugin 2 review skill"


def test_antigravity_hook_adapter_byte_cap_and_bypass(tmp_path: Path) -> None:
    small_dir = tmp_path / "small-skill"
    small_dir.mkdir()
    (small_dir / "SKILL.md").write_text(
        "---\nname: small-skill\ndescription: Small skill\n---\n\nRun small steps.",
        encoding="utf-8",
    )
    large_dir = tmp_path / "large-skill"
    large_dir.mkdir()
    (large_dir / "SKILL.md").write_text(
        "---\nname: large-skill\ndescription: Large skill\n---\n\n" + ("X" * 12000),
        encoding="utf-8",
    )

    s_small = SkillMetadata(
        name="small-skill",
        description="Small skill",
        category="engineering.workflow",
        path=small_dir,
        provenance="astack",
    )
    s_large = SkillMetadata(
        name="large-skill",
        description="Large skill",
        category="decision.review",
        path=large_dir,
        provenance="gstack",
    )

    res = ResolutionResult(
        gate=GateResult(should_route=True, tier=2, reason="domain_match"),
        selected_skills=[s_small, s_large],
        confidence="high",
    )

    adapter = get_adapter("antigravity-hook")
    assert isinstance(adapter, AntigravityHookAdapter)
    payload = adapter.build_payload(res, "Review and refactor")
    out_obj = json.loads(adapter.format_output(payload))
    msg = out_obj["injectSteps"][0]["systemMessage"]["systemMessage"]

    assert len(msg.encode("utf-8")) <= 10000
    assert "Run small steps." in msg
    assert "Read full runbook before acting" in msg
    assert "XXXXXXXX" not in msg

    bypassed = ResolutionResult(
        gate=GateResult(should_route=False, tier=0, reason="casual"),
        selected_skills=[],
        confidence="none",
    )
    bypass_pl = adapter.build_payload(bypassed, "hi")
    assert json.loads(adapter.format_output(bypass_pl)) == {}


def test_antigravity_hook_dedup_slash_and_fail_open(tmp_path: Path, monkeypatch) -> None:
    skills_root = tmp_path / "skills"
    _write_skill(
        skills_root,
        "gstack-review",
        "gstack-review",
        "Pre-landing diff review for bugs and regressions.",
        body="Check diff carefully.",
    )
    _write_skill(
        skills_root,
        "karpathy-guidelines",
        "karpathy-guidelines",
        "Simplicity first, surgical changes, and goal-driven execution.",
        body="Think before coding.",
    )

    state_file = tmp_path / "hook_state.json"
    monkeypatch.setenv("TAXONOMY_HOOK_STATE_PATH", str(state_file))

    # 1. Turn 1 -> injects systemMessage
    turn1 = json.dumps({
        "conversationId": "conv-1",
        "lastUserInput": "Run a pre-landing code review on my diff using gstack-review",
        "cwd": str(tmp_path),
    })
    out1 = json.loads(run_hook(raw_stdin=turn1, skills_roots=[skills_root]))
    assert "injectSteps" in out1
    msg1 = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "gstack-review" in msg1

    # 2. Repeat PreInvocation within same turn -> deduplicated to {}
    out1_repeat = json.loads(run_hook(raw_stdin=turn1, skills_roots=[skills_root]))
    assert out1_repeat == {}

    # 3. Turn 2 new prompt with explicit /karpathy-guidelines slash command -> re-injects
    turn2 = json.dumps({
        "conversationId": "conv-1",
        "lastUserInput": "/karpathy-guidelines refactor cleanly",
        "cwd": str(tmp_path),
    })
    out2 = json.loads(run_hook(raw_stdin=turn2, skills_roots=[skills_root]))
    assert "injectSteps" in out2
    assert "karpathy-guidelines" in out2["injectSteps"][0]["systemMessage"]["systemMessage"]

    # 4. Casual prompt -> {}
    casual = json.dumps({"conversationId": "conv-2", "lastUserInput": "thanks!"})
    assert json.loads(run_hook(raw_stdin=casual, skills_roots=[skills_root])) == {}

    # 5. Malformed stdin via real subprocess -> {} and exit code 0
    proc = subprocess.run(
        [sys.executable, "-m", "taxonomy.antigravity_hook"],
        input="not valid json",
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout.strip()) == {}


def test_load_pool_skill_roots_and_shortlist_adapter(tmp_path: Path) -> None:
    from taxonomy.indexer import load_pool_skill_roots

    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()

    _write_skill(pool_dir / "gstack" / "skills", "gstack-review", "gstack-review", "Review branch diffs.")
    (pool_dir / "gstack" / "pool.json").write_text('{"name": "gstack"}\n', encoding="utf-8")

    _write_skill(pool_dir / "disabled-pack" / "skills", "skip-me", "skip-me", "Should be skipped.")
    (pool_dir / "disabled-pack" / "pool.json").write_text('{"name": "disabled-pack", "disabled": true}\n', encoding="utf-8")

    roots = load_pool_skill_roots(pool_dir=pool_dir)
    assert [name for name, _ in roots] == ["gstack"]

    cand_a = SkillMetadata(
        name="gstack-review",
        description="Pre-landing diff review for structural bugs and regressions.",
        category="decision.review",
        path=pool_dir / "gstack" / "skills" / "gstack-review",
        provenance="gstack",
    )
    cand_b = SkillMetadata(
        name="code-review",
        description="Review branch changes along Standards and Spec axes.",
        category="decision.review",
        path=tmp_path / "code-review",
        provenance="mstack",
    )
    res = ResolutionResult(
        gate=GateResult(should_route=True, tier=2, reason="domain_match"),
        selected_skills=[cand_a, cand_b],
        confidence="medium",
        confidence_score=0.58,
        margin=0.6,
        relative_margin=0.05,
        dispatch_mode="shortlist",
    )
    adapter = get_adapter("antigravity-hook")
    pl = adapter.build_payload(res, "Review branch changes", shortlist_candidates=[cand_a, cand_b])
    out_obj = json.loads(adapter.format_output(pl))
    msg = out_obj["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<taxonomy-shortlist" in msg
    assert "gstack-review" in msg
    assert "code-review" in msg
    assert "read_file" in msg
    assert len(msg.encode("utf-8")) <= 1400

