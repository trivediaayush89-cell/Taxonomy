from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from taxonomy.adapters import ClaudeCodeAdapter
from taxonomy.indexer import SkillIndexer
from taxonomy.resolver import SkillResolver


REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = REPO_ROOT / "benchmarks" / "catalog"


@pytest.fixture(scope="module")
def catalog_resolver() -> SkillResolver:
    indexer = SkillIndexer([CATALOG_DIR])
    indexer.scan()
    return SkillResolver(indexer, max_skills=3, enable_triad=False)


def test_context_enrichment_vague_prompt_frontend_tsx(catalog_resolver: SkillResolver) -> None:
    res = catalog_resolver.resolve(
        "this is broken, fix it",
        touched_files=["src/components/Navbar.tsx"],
    )
    selected = [s.name for s in res.selected_skills]
    assert res.gate.should_route is True
    assert res.abstained is False
    assert any(
        s in selected
        for s in ("frontend-ui-engineering", "vercel-react-best-practices", "impeccable", "design-taste-frontend")
    ), f"Expected a frontend skill, got {selected}"
    assert "solidity-developer" not in selected


def test_context_enrichment_vague_prompt_solidity_sol(catalog_resolver: SkillResolver) -> None:
    res = catalog_resolver.resolve(
        "this is broken, fix it",
        touched_files=["contracts/Vault.sol"],
    )
    selected = [s.name for s in res.selected_skills]
    assert res.gate.should_route is True
    assert res.abstained is False
    assert "solidity-developer" in selected or "smart-contract-auditor" in selected, f"Got {selected}"

    # Also verify single string touched_files input is split cleanly rather than iterated per-char
    res_str = catalog_resolver.resolve(
        "this is broken, fix it",
        touched_files="contracts/Vault.sol",  # type: ignore[arg-type]
    )
    selected_str = [s.name for s in res_str.selected_skills]
    assert "solidity-developer" in selected_str or "smart-contract-auditor" in selected_str, f"Got {selected_str}"


def test_context_enrichment_vague_prompt_postgres_error(catalog_resolver: SkillResolver) -> None:
    res = catalog_resolver.resolve(
        "this is broken, fix it",
        error_text="psycopg2.OperationalError: deadlock detected",
    )
    selected = [s.name for s in res.selected_skills]
    assert res.gate.should_route is True
    assert res.abstained is False
    assert "postgres-optimizer" in selected, f"Got {selected}"


def test_context_enrichment_vague_prompt_git_diff(catalog_resolver: SkillResolver) -> None:
    res = catalog_resolver.resolve(
        "this is broken, fix it",
        git_diff=(
            "diff --git a/contracts/Vault.sol b/contracts/Vault.sol\n"
            "+ pragma solidity ^0.8.20;\n"
            "+ contract Vault { function withdraw() external {} }\n"
        ),
    )
    selected = [s.name for s in res.selected_skills]
    assert res.gate.should_route is True
    assert "solidity-developer" in selected or "smart-contract-auditor" in selected, f"Got {selected}"


def test_generic_name_parts_do_not_over_dispatch(catalog_resolver: SkillResolver, tmp_path: Path) -> None:
    res_landing = catalog_resolver.resolve("build an AI developer tool landing page")
    landing_names = [s.name for s in res_landing.selected_skills]
    assert "solidity-developer" not in landing_names, f"Got {landing_names}"

    res_table = catalog_resolver.resolve("build an interactive React data table component")
    table_names = [s.name for s in res_table.selected_skills]
    assert "frontend-ui-engineering" in table_names
    assert res_table.primary_skill == "frontend-ui-engineering"

    # Generic role tokens in a multi-word skill name must not pollute tf_name
    skill_dir = tmp_path / "custom-data-engineer"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: custom-data-engineer\n"
        "description: Orchestrates Spark and Airflow ETL batch jobs.\n"
        "category: data.pipeline\n"
        "tags: [spark, airflow, etl]\n"
        "---\n# Custom Data Engineer\n",
        encoding="utf-8",
    )
    ui_dir = tmp_path / "react-ui"
    ui_dir.mkdir(parents=True)
    (ui_dir / "SKILL.md").write_text(
        "---\n"
        "name: react-ui\n"
        "description: Interactive React tables, forms, and UI components.\n"
        "category: frontend.engineering\n"
        "tags: [react, table, components]\n"
        "---\n# React UI\n",
        encoding="utf-8",
    )
    idx = SkillIndexer([tmp_path])
    idx.scan()
    syn_resolver = SkillResolver(idx, max_skills=3, enable_triad=False)
    syn_res = syn_resolver.resolve("build a React data table")
    syn_names = [s.name for s in syn_res.selected_skills]
    assert "react-ui" in syn_names
    assert "custom-data-engineer" not in syn_names, f"Got {syn_names}"


def test_primary_skill_preserved_across_dag_reorder(tmp_path: Path) -> None:
    base_dir = tmp_path / "backend-architecture"
    base_dir.mkdir(parents=True)
    (base_dir / "SKILL.md").write_text(
        "---\n"
        "name: backend-architecture\n"
        "description: Core backend service architecture, boundaries, and persistence patterns.\n"
        "category: engineering\n"
        "tags: [backend, architecture, api]\n"
        "---\n"
        "# Backend Architecture\n"
        "General architecture guidelines for server services.\n",
        encoding="utf-8",
    )

    leaf_dir = tmp_path / "fastapi-pro"
    leaf_dir.mkdir(parents=True)
    (leaf_dir / "SKILL.md").write_text(
        "---\n"
        "name: fastapi-pro\n"
        "description: Build high-throughput FastAPI endpoints with Pydantic v2 validation and async routers.\n"
        "category: engineering\n"
        "tags: [fastapi, pydantic, async, router]\n"
        "requires: [backend-architecture]\n"
        "---\n"
        "# FastAPI Pro\n"
        "Use FastAPI APIRouter, Pydantic BaseModel schemas, and async lifespan handlers.\n",
        encoding="utf-8",
    )

    indexer = SkillIndexer([tmp_path])
    indexer.scan()
    resolver = SkillResolver(indexer, max_skills=3, enable_triad=False)
    prompt = "build a fastapi router with pydantic validation"
    res = resolver.resolve(prompt)

    selected_names = [s.name for s in res.selected_skills]
    assert res.abstained is False
    assert res.primary_skill == "fastapi-pro"
    assert res.to_dict()["primary_skill"] == "fastapi-pro"
    assert selected_names == ["backend-architecture", "fastapi-pro"]

    payload = ClaudeCodeAdapter().build_payload(res, prompt)
    assert payload.raw_payload["taxonomy"]["primary_skill"] == "fastapi-pro"


def test_cli_resolve_and_hook_with_files_and_error_flags(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["TAXONOMY_DISABLE_TELEMETRY"] = "1"

    resolve_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxonomy.cli",
            "resolve",
            "this is broken, fix it",
            "--skills-dir",
            str(CATALOG_DIR),
            "--files",
            "contracts/Vault.sol",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert resolve_proc.returncode == 0, resolve_proc.stderr
    assert "solidity-developer" in resolve_proc.stdout or "smart-contract-auditor" in resolve_proc.stdout

    hook_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "taxonomy.cli",
            "hook",
            "this is broken, fix it",
            "--skills-dir",
            str(CATALOG_DIR),
            "--error",
            "psycopg2.OperationalError: deadlock detected",
            "--agent",
            "claude",
            "--json",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert hook_proc.returncode == 0, hook_proc.stderr
    hook_data = json.loads(hook_proc.stdout)
    taxonomy_meta = hook_data.get("taxonomy", {})
    assert "postgres-optimizer" in taxonomy_meta.get("selected_skills", [])
