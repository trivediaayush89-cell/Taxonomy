"""Fail-open, deduplicated PreInvocation hook runner for Google Antigravity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional

_LEADING_SLASH_RE = re.compile(r"^\s*/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})\b")
_MAX_STATE_ENTRIES = 100


def get_hook_state_path() -> Path:
    """Resolve rolling hook deduplication state path."""
    override = os.getenv("TAXONOMY_HOOK_STATE_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return Path("~/.gemini/antigravity/taxonomy_hook_state.json").expanduser()


def _load_hook_state(state_path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        if not state_path.is_file():
            return {}
        data = json.loads(state_path.read_text(encoding="utf-8"))
        convs = data.get("conversations", {}) if isinstance(data, dict) else {}
        return dict(convs) if isinstance(convs, dict) else {}
    except Exception:
        return {}


def _save_hook_state(state_path: Path, conversations: Dict[str, Dict[str, Any]]) -> None:
    try:
        if len(conversations) > _MAX_STATE_ENTRIES:
            ordered = sorted(
                conversations.items(),
                key=lambda kv: float(kv[1].get("ts", 0.0)) if isinstance(kv[1], dict) else 0.0,
                reverse=True,
            )[:_MAX_STATE_ENTRIES]
            conversations = dict(ordered)

        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(
            json.dumps({"version": 1, "conversations": conversations}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, state_path)
    except Exception:
        pass


def _extract_prompt_and_workspace(payload: Dict[str, Any]) -> tuple[str, Optional[str]]:
    prompt = ""
    for key in ("lastUserInput", "prompt", "user_prompt", "query", "message"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            prompt = val.strip()
            break

    workspace: Optional[str] = None
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list) and ws_paths:
        first_ws = ws_paths[0]
        if isinstance(first_ws, str) and first_ws.strip():
            workspace = first_ws.strip()
    if not workspace and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
        workspace = payload["cwd"].strip()

    return prompt, workspace


def _resolve_slash_prefer(prompt: str, indexer: Any) -> Optional[str]:
    m = _LEADING_SLASH_RE.match(prompt)
    if not m:
        return None
    token = m.group(1).lower()
    candidates = [
        token,
        f"gstack-{token}",
        f"pstack-{token}",
        f"mstack-{token}",
        f"astack-{token}",
        f"karpathy-{token}",
    ]
    for cand in candidates:
        sk = indexer.get_skill(cand)
        if sk is not None and getattr(sk, "status", "active") != "deprecated":
            return sk.name
    return None


def run_hook(
    raw_stdin: Optional[str] = None,
    skills_roots: Optional[List[Path | str]] = None,
) -> str:
    """Evaluate an Antigravity PreInvocation stdin JSON payload and return stdout JSON."""
    if raw_stdin is None:
        if sys.stdin is None or sys.stdin.isatty():
            return "{}"
        raw_stdin = sys.stdin.read()

    raw_text = (raw_stdin or "").strip()
    if not raw_text:
        return "{}"

    try:
        payload = json.loads(raw_text)
    except Exception:
        return "{}"

    if not isinstance(payload, dict):
        return "{}"

    prompt, workspace = _extract_prompt_and_workspace(payload)
    if not prompt:
        return "{}"

    conv_id = str(payload.get("conversationId") or "").strip()
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    state_path = get_hook_state_path()

    if conv_id:
        state = _load_hook_state(state_path)
        prev = state.get(conv_id)
        if isinstance(prev, dict) and prev.get("prompt_hash") == prompt_hash:
            return "{}"
        state[conv_id] = {"prompt_hash": prompt_hash, "ts": time.time()}
        _save_hook_state(state_path, state)

    from taxonomy import hook as _hook_mod
    from taxonomy.adapters import get_adapter
    from taxonomy.indexer import SkillIndexer

    # Ensure indexer exists so explicit /slash commands can resolve exact or stack-prefixed skills
    if skills_roots is not None:
        if _hook_mod._GLOBAL_INDEXER is None or _hook_mod._GLOBAL_ROOTS_KEY != _hook_mod._normalize_roots_key(skills_roots):
            _hook_mod.init_dispatcher(skills_roots=skills_roots, max_skills=4, workspace_root=workspace)
    elif _hook_mod._GLOBAL_INDEXER is None:
        _hook_mod.init_dispatcher(max_skills=4, workspace_root=workspace)

    indexer = _hook_mod._GLOBAL_INDEXER or SkillIndexer(skills_roots)
    prefer = _resolve_slash_prefer(prompt, indexer)
    force_route = prefer is not None

    result = _hook_mod.dispatch_prompt(
        prompt=prompt,
        skills_roots=skills_roots,
        max_skills=4,
        force_route=force_route,
        prefer=prefer,
        workspace_root=workspace,
    )

    fallbacks = []
    if result.selected_skills:
        resolver = _hook_mod._GLOBAL_RESOLVER
        sel_names = {s.name for s in result.selected_skills}
        scored_runners = sorted(
            (n for n, sc in result.skill_scores.items() if n not in sel_names and sc.final_score > 0),
            key=lambda n: (-result.skill_scores[n].final_score, n),
        )
        for name in scored_runners:
            sk = indexer.get_skill(name)
            if sk and sk.status != "deprecated" and not (resolver and resolver._is_skill_trust_blocked(sk)):
                fallbacks.append(sk)
                if len(fallbacks) >= 3:
                    break

    adapter = get_adapter("antigravity-hook")
    adapter_payload = adapter.build_payload(result, prompt, fallback_candidates=fallbacks)
    return adapter.format_output(adapter_payload, as_json=True)


def main() -> None:
    """CLI entrypoint for Antigravity hooks.json PreInvocation command."""
    try:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(run_hook())
    except Exception:
        print("{}")


if __name__ == "__main__":
    main()
