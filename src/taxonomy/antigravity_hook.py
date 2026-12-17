"""Fail-open, daemon-accelerated, stateful multi-turn hook runner for Google Antigravity."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional

from taxonomy.pragmatics import NATIVE_SLASH_COMMANDS, _UNIX_PATH_NAMES

_SLASH_COMMAND_RE = re.compile(r"(?:^|[\s\"'`(\[{])/([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})(?![/.\w-])")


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


def _resolve_slash_prefers(prompt: str, indexer: Any) -> List[str]:
    """Resolve ALL explicit non-native /skill slash tokens in order (Issue 21)."""
    prefers: List[str] = []
    seen = set()
    for m in _SLASH_COMMAND_RE.finditer(prompt):
        token = m.group(1).lower()
        if token in NATIVE_SLASH_COMMANDS or token in _UNIX_PATH_NAMES:
            continue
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
                if sk.name not in seen:
                    prefers.append(sk.name)
                    seen.add(sk.name)
                break
    return prefers


def _resolve_slash_prefer(prompt: str, indexer: Any) -> Optional[str]:
    """Backward-compatible single-target helper returning the first /slash skill match."""
    prefers = _resolve_slash_prefers(prompt, indexer)
    return prefers[0] if prefers else None


def run_hook(
    raw_stdin: Optional[str] = None,
    skills_roots: Optional[List[Path | str]] = None,
    event: str = "pre-invocation",
    bypass_daemon: bool = False,
) -> str:
    """Evaluate an Antigravity PreInvocation, PostToolUse, or Stop hook JSON payload cleanly."""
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

    ev = (event or "pre-invocation").strip().lower()

    # Fast path via warm loopback daemon when custom skills_roots aren't overridden
    if not bypass_daemon and skills_roots is None:
        from taxonomy.daemon import try_forward_to_daemon
        forwarded = try_forward_to_daemon(ev, payload)
        if forwarded is not None:
            return forwarded

    if ev in ("post-tool", "post_tool", "post-tool-use", "post_tool_use", "posttooluse"):
        from taxonomy.session_memory import handle_post_tool_use
        return json.dumps(handle_post_tool_use(payload))
    if ev == "stop":
        from taxonomy.session_memory import handle_stop
        return json.dumps(handle_stop(payload))

    prompt, workspace = _extract_prompt_and_workspace(payload)
    if not prompt:
        return "{}"

    from taxonomy.gate import CASUAL_EXACT_MATCHES, CASUAL_PREFIXES
    from taxonomy.pragmatics import classify_speech_act
    from taxonomy.session_memory import (
        augment_followup_prompt,
        check_and_record_turn_dedup,
        get_hook_state_path,
        is_followup_prompt,
        record_pre_invocation_outcome,
    )

    # Zero-I/O speech-act & casual fast-path BEFORE any disk/cache/session state touch (Issue 22)
    prag_fast = classify_speech_act(prompt)
    followup_hint = is_followup_prompt(prompt)
    low_clean = (prag_fast.directive.directive_text or "").strip().lower()
    if not followup_hint and not prag_fast.directive.explicit_skill_slashes:
        if prag_fast.should_veto:
            return "{}"
        if low_clean in CASUAL_EXACT_MATCHES or any(low_clean.startswith(p) for p in CASUAL_PREFIXES):
            return "{}"

    conv_id = str(payload.get("conversationId") or payload.get("conversation_id") or "").strip()
    turn_id = payload.get("turnId") or payload.get("stepId") or payload.get("invocationId")
    state_path = get_hook_state_path()

    if conv_id and check_and_record_turn_dedup(
        conv_id=conv_id,
        prompt=prompt,
        turn_id=str(turn_id) if turn_id is not None else None,
        state_path=state_path,
    ):
        return "{}"

    (
        effective_prompt,
        merged_prefers,
        extra_files,
        extra_err,
        recently_injected,
    ) = augment_followup_prompt(
        conv_id=conv_id,
        prompt=prompt,
        prefers=[],
        state_path=state_path,
        workspace_root=workspace,
    )
    if prag_fast.should_veto and not merged_prefers and not prag_fast.directive.explicit_skill_slashes:
        return "{}"
    if (
        not merged_prefers
        and not prag_fast.directive.explicit_skill_slashes
        and (low_clean in CASUAL_EXACT_MATCHES or any(low_clean.startswith(p) for p in CASUAL_PREFIXES))
    ):
        return "{}"

    from taxonomy import hook as _hook_mod
    from taxonomy.adapters import get_adapter
    from taxonomy.indexer import SkillIndexer

    # Ensure indexer exists so explicit /slash commands can resolve exact or stack-prefixed skills
    if skills_roots is not None:
        if _hook_mod._GLOBAL_INDEXER is None or _hook_mod._GLOBAL_ROOTS_KEY != _hook_mod._normalize_roots_key(skills_roots):
            _hook_mod.init_dispatcher(skills_roots=skills_roots, max_skills=3, workspace_root=workspace)
    else:
        default_key = _hook_mod._normalize_roots_key(None)
        if _hook_mod._GLOBAL_INDEXER is None or _hook_mod._GLOBAL_ROOTS_KEY != default_key:
            _hook_mod.init_dispatcher(max_skills=3, workspace_root=workspace)

    indexer = _hook_mod._GLOBAL_INDEXER or SkillIndexer(skills_roots)
    slash_prefers = _resolve_slash_prefers(prompt, indexer)
    for sp in slash_prefers:
        if sp not in merged_prefers:
            merged_prefers.insert(0, sp)
    force_route = len(merged_prefers) > 0

    effective_max_skills = max(3, len(merged_prefers))
    enable_attribution = not bool(os.getenv("PYTEST_CURRENT_TEST")) or (
        os.getenv("TAXONOMY_ENABLE_ATTRIBUTION", "").strip().lower() in {"1", "true", "yes"}
    )

    result = _hook_mod.dispatch_prompt(
        prompt=effective_prompt,
        skills_roots=skills_roots,
        max_skills=effective_max_skills,
        force_route=force_route,
        prefer=merged_prefers or None,
        workspace_root=workspace,
        record_attribution=False,
        touched_files=extra_files,
        error_text=extra_err,
        record_usage=False,
    )

    dispatch_mode = getattr(result, "dispatch_mode", "direct")
    if (
        dispatch_mode == "direct"
        and not result.shadow_mode
        and not result.abstained
        and result.selected_skills
        and os.getenv("TAXONOMY_DISABLE_USAGE_TRACKING", "").strip().lower() not in {"1", "true", "yes"}
    ):
        _hit_names = [s.name for s in result.selected_skills]

        def _record_usage_hits(names: List[str] = _hit_names) -> None:
            try:
                from taxonomy.tracker import UsageTracker
                UsageTracker().record_hits(names)
            except Exception:
                pass

        if os.getenv("TAXONOMY_DAEMON_ASYNC_PERSIST", "").strip().lower() in {"1", "true", "yes"}:
            threading.Thread(target=_record_usage_hits, daemon=True).start()
        else:
            _record_usage_hits()

    attribution_id = result.attribution_id
    if dispatch_mode == "direct" and enable_attribution and not result.shadow_mode and not result.abstained and result.selected_skills:
        resolver_obj = _hook_mod._GLOBAL_RESOLVER
        tracker_obj = getattr(resolver_obj, "efficacy_tracker", None) if resolver_obj else None
        if tracker_obj is not None:
            try:
                eff_sess = tracker_obj.start_session(
                    skills=[s.name for s in result.selected_skills],
                    prompt=prompt,
                    workspace_root=Path(workspace) if workspace else None,
                )
                attribution_id = eff_sess.session_id
                result.attribution_id = attribution_id
            except Exception:
                pass

    resolver = _hook_mod._GLOBAL_RESOLVER
    fallbacks = []
    if dispatch_mode == "direct" and result.selected_skills:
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
    if dispatch_mode == "shortlist" and result.skill_scores:
        all_scored = sorted(
            (n for n, sc in result.skill_scores.items() if sc.final_score > 0),
            key=lambda n: (-result.skill_scores[n].final_score, n),
        )
        # Filter out synthetic triad/prereq additions using explicit selection_source (Issue 26)
        primary_scored = [
            n for n in all_scored
            if getattr(result.skill_scores[n], "selection_source", "lexical") not in ("triad", "prereq")
        ]
        ordered_names = primary_scored if len(primary_scored) >= 2 else all_scored
        shortlist_candidates = []
        for name in ordered_names:
            sk = indexer.get_skill(name)
            if sk and sk.status != "deprecated" and not (resolver and resolver._is_skill_trust_blocked(sk)):
                shortlist_candidates.append(sk)
                if len(shortlist_candidates) >= 12:
                    break

    suppress_body_skills = set(recently_injected) - set(slash_prefers)
    cluster_map = None
    if resolver and getattr(resolver, "semantic_provider", None) is not None and hasattr(resolver.semantic_provider, "get_cluster_map"):
        try:
            cluster_map = resolver.semantic_provider.get_cluster_map()
        except Exception:
            cluster_map = None
    adapter = get_adapter("antigravity-hook")
    adapter_payload = adapter.build_payload(
        result,
        prompt,
        fallback_candidates=fallbacks,
        shortlist_candidates=shortlist_candidates,
        suppress_body_skills=suppress_body_skills,
        cluster_map=cluster_map,
    )

    if conv_id and not result.shadow_mode:
        shortlist_names = [s.name for s in (shortlist_candidates or [])[:5]] if dispatch_mode == "shortlist" else []
        record_pre_invocation_outcome(
            conv_id=conv_id,
            prompt=prompt,
            dispatch_mode="abstain" if result.abstained else dispatch_mode,
            selected_skills=[s.name for s in result.selected_skills],
            shortlist_names=shortlist_names,
            attribution_id=result.attribution_id,
            workspace_root=workspace,
            state_path=state_path,
        )

    return adapter.format_output(adapter_payload, as_json=True)


def main() -> None:
    """CLI entrypoint for Antigravity hooks.json PreInvocation / PostToolUse / Stop commands."""
    try:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument(
            "--event",
            type=str,
            default=os.getenv("TAXONOMY_HOOK_EVENT", "pre-invocation"),
        )
        args, _unknown = parser.parse_known_args()
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(run_hook(event=args.event))
    except Exception:
        print("{}")


if __name__ == "__main__":
    main()
