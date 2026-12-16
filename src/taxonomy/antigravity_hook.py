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

_SLASH_COMMAND_RE = re.compile(r"(?:^|[\s\"'`(\[{])/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})(?![/.\w-])")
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
        non_empty_ws = [str(p).strip() for p in ws_paths if isinstance(p, str) and p.strip()]
        for cand_ws in non_empty_ws:
            if Path(cand_ws).exists():
                workspace = cand_ws
                break
        if not workspace and non_empty_ws:
            workspace = non_empty_ws[0]
    if not workspace and isinstance(payload.get("cwd"), str) and payload["cwd"].strip():
        workspace = payload["cwd"].strip()

    return prompt, workspace


def _resolve_slash_prefer(prompt: str, indexer: Any) -> Optional[str]:
    for m in _SLASH_COMMAND_RE.finditer(prompt):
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
            _hook_mod.init_dispatcher(skills_roots=skills_roots, max_skills=3, workspace_root=workspace)
    elif _hook_mod._GLOBAL_INDEXER is None:
        _hook_mod.init_dispatcher(max_skills=3, workspace_root=workspace)

    indexer = _hook_mod._GLOBAL_INDEXER or SkillIndexer(skills_roots)
    prefer = _resolve_slash_prefer(prompt, indexer)
    force_route = prefer is not None

    result = _hook_mod.dispatch_prompt(
        prompt=prompt,
        skills_roots=skills_roots,
        max_skills=3,
        force_route=force_route,
        prefer=prefer,
        workspace_root=workspace,
    )

    resolver = _hook_mod._GLOBAL_RESOLVER
    fallbacks = []
    if result.selected_skills:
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

    shortlist_candidates = None
    if getattr(result, "dispatch_mode", "direct") == "shortlist" and result.skill_scores:
        all_scored = sorted(
            (n for n, sc in result.skill_scores.items() if sc.final_score > 0),
            key=lambda n: (-result.skill_scores[n].final_score, n),
        )
        # Prefer genuine scored candidates over synthetic base_score=2.0 triad partners when >= 2 lexical matches exist
        lexical_first = [n for n in all_scored if result.skill_scores[n].base_score != 2.0]
        ordered_names = lexical_first if len(lexical_first) >= 2 else all_scored
        shortlist_candidates = []
        for name in ordered_names:
            sk = indexer.get_skill(name)
            if sk and sk.status != "deprecated" and not (resolver and resolver._is_skill_trust_blocked(sk)):
                shortlist_candidates.append(sk)
                if len(shortlist_candidates) >= 5:
                    break

    adapter = get_adapter("antigravity-hook")
    adapter_payload = adapter.build_payload(
        result,
        prompt,
        fallback_candidates=fallbacks,
        shortlist_candidates=shortlist_candidates,
    )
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
