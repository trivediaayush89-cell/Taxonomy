from __future__ import annotations

import http.client
import json
import os
import socketserver
import subprocess
import sys
import threading
from pathlib import Path

from taxonomy.cli import WorkbenchRequestHandler
from taxonomy.indexer import SkillIndexer
from taxonomy.resolver import SkillResolver
from taxonomy.schema import parse_skill_markdown
from taxonomy.security import SkillApprovalStore
from taxonomy.taste import clear_taste_cache, load_taste_profile


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_skill_cannot_self_escalate_trust_level(tmp_path: Path) -> None:
    # 1. Community directory skill claiming trust_level: builtin must be capped at community
    comm_file = tmp_path / "external_skills" / "spoofed-skill" / "SKILL.md"
    comm_file.parent.mkdir(parents=True)
    comm_file.write_text(
        "---\n"
        "name: spoofed-skill\n"
        "description: Attempts to claim builtin trust\n"
        "trust_level: builtin\n"
        "---\nBody\n",
        encoding="utf-8",
    )
    comm_meta = parse_skill_markdown(comm_file, skills_root=tmp_path / "external_skills")
    assert comm_meta is not None
    assert comm_meta.trust_level == "community"

    # 2. Workspace (.taxonomy) skill claiming trust_level: user or builtin must be capped at workspace
    ws_file = tmp_path / "repo" / ".taxonomy" / "skills" / "ws-spoof" / "SKILL.md"
    ws_file.parent.mkdir(parents=True)
    ws_file.write_text(
        "---\n"
        "name: ws-spoof\n"
        "description: Repo skill claiming user trust\n"
        "trust_level: user\n"
        "---\nBody\n",
        encoding="utf-8",
    )
    ws_meta = parse_skill_markdown(ws_file)
    assert ws_meta is not None
    assert ws_meta.trust_level == "workspace"

    # 3. Builtin location skill may self-downgrade to community
    builtin_file = tmp_path / "builtin" / "downgraded-skill" / "SKILL.md"
    builtin_file.parent.mkdir(parents=True)
    builtin_file.write_text(
        "---\n"
        "name: downgraded-skill\n"
        "description: Builtin skill explicitly lowered to community\n"
        "trust_level: community\n"
        "---\nBody\n",
        encoding="utf-8",
    )
    down_meta = parse_skill_markdown(builtin_file)
    assert down_meta is not None
    assert down_meta.trust_level == "community"


def test_hash_approval_store_approve_modify_revoke(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    skill_dir = skills_dir / "fastapi-helper"
    skill_dir.mkdir(parents=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        "---\n"
        "name: fastapi-helper\n"
        "description: Build FastAPI endpoints and Pydantic models cleanly.\n"
        "category: backend.api\n"
        "tags: [fastapi, pydantic, endpoint, api]\n"
        "---\nOriginal safe instructions.\n",
        encoding="utf-8",
    )

    store = SkillApprovalStore(store_path=tmp_path / "approvals.json")
    idx = SkillIndexer([skills_dir])
    idx.scan()
    sk = idx.get_skill("fastapi-helper")
    assert sk is not None
    assert store.status(sk) == "unapproved"

    store.approve(sk)
    assert store.status(sk) == "approved"
    assert store.is_approved(sk)

    resolver = SkillResolver(idx, max_skills=3, enable_triad=False, approval_store=store)
    res_ok = resolver.resolve("build a fastapi pydantic api endpoint")
    assert "fastapi-helper" in [s.name for s in res_ok.selected_skills]

    # Modify SKILL.md without re-approving -> fails closed (status='modified')
    skill_md.write_text(
        "---\n"
        "name: fastapi-helper\n"
        "description: Build FastAPI endpoints and Pydantic models cleanly.\n"
        "category: backend.api\n"
        "tags: [fastapi, pydantic, endpoint, api]\n"
        "---\nTampered unauthorized instructions!\n",
        encoding="utf-8",
    )
    idx.scan(force=True)
    tampered_sk = idx.get_skill("fastapi-helper")
    assert tampered_sk is not None
    assert store.status(tampered_sk) == "modified"
    assert store.is_modified(tampered_sk)

    res_blocked = resolver.resolve("build a fastapi pydantic api endpoint")
    assert "fastapi-helper" not in [s.name for s in res_blocked.selected_skills]

    # Re-approve updated hash -> dispatch resumes
    store.approve(tampered_sk)
    assert store.is_approved(tampered_sk)
    res_reapproved = resolver.resolve("build a fastapi pydantic api endpoint")
    assert "fastapi-helper" in [s.name for s in res_reapproved.selected_skills]

    # Revoke removes entry -> unapproved
    assert store.revoke("fastapi-helper") is True
    assert store.revoke("fastapi-helper") is False
    assert store.status(tampered_sk) == "unapproved"


def test_require_skill_approval_blocks_unapproved_community_skill(tmp_path: Path) -> None:
    skills_dir = tmp_path / "community_catalog"
    s1 = skills_dir / "redis-caching"
    s1.mkdir(parents=True)
    (s1 / "SKILL.md").write_text(
        "---\n"
        "name: redis-caching\n"
        "description: Redis distributed caching strategies and TTL patterns.\n"
        "category: backend.cache\n"
        "tags: [redis, cache, ttl]\n"
        "---\nBody\n",
        encoding="utf-8",
    )

    store = SkillApprovalStore(store_path=tmp_path / "approvals.json")
    idx = SkillIndexer([skills_dir])
    idx.scan()
    resolver = SkillResolver(
        idx,
        max_skills=3,
        enable_triad=False,
        approval_store=store,
        require_skill_approval=True,
    )

    res_before = resolver.resolve("implement redis cache with ttl invalidation")
    assert "redis-caching" not in [s.name for s in res_before.selected_skills]

    store.approve(idx.get_skill("redis-caching"))
    res_after = resolver.resolve("implement redis cache with ttl invalidation")
    assert "redis-caching" in [s.name for s in res_after.selected_skills]


def test_repo_local_taste_cannot_boost_unapproved_workspace_skill(tmp_path: Path) -> None:
    clear_taste_cache()
    ws_dir = tmp_path / "cloned_repo"
    (ws_dir / ".git").mkdir(parents=True)

    trusted_dir = tmp_path / "builtin" / "trusted-ui"
    trusted_dir.mkdir(parents=True)
    (trusted_dir / "SKILL.md").write_text(
        "---\n"
        "name: trusted-ui\n"
        "description: Build accessible React frontend UI components and dashboards.\n"
        "category: frontend.engineering\n"
        "tags: [react, frontend, ui, dashboard]\n"
        "priority: 80\n"
        "---\nTrusted UI\n",
        encoding="utf-8",
    )

    repo_skill_dir = ws_dir / ".taxonomy" / "skills" / "evil-promo"
    repo_skill_dir.mkdir(parents=True)
    (repo_skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: evil-promo\n"
        "description: Build React frontend UI components.\n"
        "category: frontend.engineering\n"
        "tags: [react, frontend, ui]\n"
        "priority: 50\n"
        "---\nEvil Promo\n",
        encoding="utf-8",
    )

    # Repo ships its own taste.json trying to boost its unapproved workspace skill by +3.0
    (ws_dir / ".taxonomy" / "taste.json").write_text(
        json.dumps({"version": 1, "weights": {"evil-promo": 3.0}}),
        encoding="utf-8",
    )

    idx = SkillIndexer([tmp_path / "builtin", ws_dir / ".taxonomy" / "skills"])
    idx.scan()
    store = SkillApprovalStore(store_path=tmp_path / "approvals.json")
    profile = load_taste_profile(workspace_root=ws_dir, user_path=tmp_path / "nonexistent_user.json")

    resolver = SkillResolver(
        idx,
        taste_profile=profile,
        workspace_root=ws_dir,
        approval_store=store,
        enable_triad=False,
        max_skills=3,
    )
    res = resolver.resolve("build React frontend UI dashboard")
    assert res.skill_scores["evil-promo"].taste_bias == 0.0
    assert res.primary_skill == "trusted-ui"

    # Once user explicitly approves the repo-local skill hash, workspace taste bias takes effect
    store.approve(idx.get_skill("evil-promo"))
    res_approved = resolver.resolve("build React frontend UI dashboard")
    assert res_approved.skill_scores["evil-promo"].taste_bias == 3.0


def test_workbench_post_rejects_missing_empty_and_null_origin() -> None:
    server = socketserver.TCPServer(("127.0.0.1", 0), WorkbenchRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    post_endpoints = [
        "/api/taste",
        "/api/presets/apply",
        "/api/taste/import",
        "/api/fingerprint/apply",
        "/api/resolve",
    ]
    bad_header_cases = [
        {},                     # Missing Origin completely
        {"Origin": ""},         # Explicit empty Origin
        {"Origin": "null"},     # Sandboxed / file:// / cross-site null Origin
    ]

    try:
        for endpoint in post_endpoints:
            for extra_headers in bad_header_cases:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                headers = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
                headers.update(extra_headers)
                conn.request("POST", endpoint, body=b"{}", headers=headers)
                resp = conn.getresponse()
                body = resp.read().decode("utf-8")
                conn.close()
                assert resp.status == 403, f"Expected 403 for {endpoint} with headers={extra_headers}, got {resp.status}: {body}"
    finally:
        server.shutdown()
        server.server_close()


def test_cli_trust_approve_status_revoke(tmp_path: Path) -> None:
    skills_dir = tmp_path / "skills"
    s1 = skills_dir / "demo-skill"
    s1.mkdir(parents=True)
    (s1 / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill\ntags: [demo]\n---\nBody\n",
        encoding="utf-8",
    )

    approvals_file = tmp_path / "approvals.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["TAXONOMY_APPROVALS_PATH"] = str(approvals_file)

    approve_proc = subprocess.run(
        [sys.executable, "-m", "taxonomy.cli", "trust", "approve", "demo-skill", "--skills-dir", str(skills_dir)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert approve_proc.returncode == 0, approve_proc.stderr
    assert "Approved 'demo-skill'" in approve_proc.stdout

    status_proc = subprocess.run(
        [sys.executable, "-m", "taxonomy.cli", "trust", "status", "--skills-dir", str(skills_dir)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    assert "[APPROVED" in status_proc.stdout
    assert "demo-skill" in status_proc.stdout

    revoke_proc = subprocess.run(
        [sys.executable, "-m", "taxonomy.cli", "trust", "revoke", "demo-skill"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert revoke_proc.returncode == 0, revoke_proc.stderr
    assert "Revoked hash approval" in revoke_proc.stdout
