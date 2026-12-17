"""In-process integration hook for development-director and Antigravity orchestrators."""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

from taxonomy.indexer import DEFAULT_SKILL_ROOTS, SkillIndexer, resolve_default_skill_roots
from taxonomy.models import GateResult, ResolutionResult
from taxonomy.resolver import SkillResolver

logger = logging.getLogger("taxonomy.hook")

_GLOBAL_INDEXER: Optional[SkillIndexer] = None
_GLOBAL_RESOLVER: Optional[SkillResolver] = None
_GLOBAL_ROOTS_KEY: Optional[Tuple[str, ...]] = None


def _normalize_roots_key(skills_roots: Optional[List[Path | str]]) -> Tuple[str, ...]:
    if skills_roots is not None:
        return tuple(str(Path(r).expanduser().resolve(strict=False)) for r in skills_roots)
    roots, excluded = resolve_default_skill_roots()
    root_strs = [str(r.resolve(strict=False)) for r in roots]
    if excluded:
        root_strs.append("__excluded__:" + ",".join(sorted(excluded)))
    return tuple(root_strs)


def init_dispatcher(
    skills_roots: Optional[List[Path | str]] = None,
    max_skills: Optional[int] = None,
    workspace_root: Optional[Path | str] = None,
) -> None:
    """Initialize or refresh the in-memory global dispatcher singleton."""
    global _GLOBAL_INDEXER, _GLOBAL_RESOLVER, _GLOBAL_ROOTS_KEY
    _GLOBAL_ROOTS_KEY = _normalize_roots_key(skills_roots)
    _GLOBAL_INDEXER = SkillIndexer(skills_roots)
    _GLOBAL_INDEXER.scan()
    _GLOBAL_RESOLVER = SkillResolver(_GLOBAL_INDEXER, max_skills=max_skills, workspace_root=workspace_root)


def dispatch_prompt(
    prompt: str,
    skills_roots: Optional[List[Path | str]] = None,
    max_skills: Optional[int] = None,
    force_route: bool = False,
    phase: Optional[str] = None,
    prefer: Optional[str | List[str]] = None,
    workspace_root: Optional[Path | str] = None,
    record_attribution: bool = False,
    enable_triad: Optional[bool] = None,
    shadow_mode: bool = False,
    touched_files: Optional[List[str]] = None,
    error_text: Optional[str] = None,
    git_diff: Optional[str] = None,
    record_usage: bool = True,
) -> ResolutionResult:
    """Fail-open in-process library call to route user prompt to matching skills.

    Guarantees:
    - Never throws an unhandled exception (fails open).
    - Sub-millisecond gate execution on casual chat.
    - Respects dynamic skills_roots and max_skills changes across calls.
    - Phase-aware filtering when phase is specified ('architecture', 'implementation', 'verification', 'review').
    - Deterministic taste preferences and CLI prefer overrides.
    - Optional zero-token outcome-based attribution session recording.
    - Shadow mode support for non-disruptive routing evaluation without altering agent prompt.
    - Persistent usage logging of selected skill hits across invocations.
    """
    global _GLOBAL_RESOLVER, _GLOBAL_INDEXER, _GLOBAL_ROOTS_KEY
    try:
        requested_key = _normalize_roots_key(skills_roots)
        if _GLOBAL_RESOLVER is None or _GLOBAL_INDEXER is None or _GLOBAL_ROOTS_KEY != requested_key:
            init_dispatcher(skills_roots, max_skills=max_skills, workspace_root=workspace_root)
        else:
            if max_skills is not None:
                _GLOBAL_RESOLVER.max_skills = max_skills
            else:
                from taxonomy.resolver import compute_dynamic_budget
                active_cnt = len([s for s in _GLOBAL_INDEXER.all_skills if s.status != "deprecated"])
                _GLOBAL_RESOLVER.max_skills = compute_dynamic_budget(active_cnt)
            # Quick check if mtime changed on disk (almost free in-memory)
            _GLOBAL_INDEXER.scan(force=False)
            from taxonomy.taste import load_taste_profile
            _GLOBAL_RESOLVER.taste_profile = load_taste_profile(workspace_root=workspace_root)
            resolved_ws = Path(workspace_root).resolve() if workspace_root else None
            if _GLOBAL_RESOLVER.workspace_root != resolved_ws:
                _GLOBAL_RESOLVER.workspace_root = resolved_ws
                if resolved_ws is not None:
                    try:
                        from taxonomy.fingerprint import detect_project_fingerprint
                        _GLOBAL_RESOLVER.fingerprint = detect_project_fingerprint(resolved_ws)
                    except Exception:
                        _GLOBAL_RESOLVER.fingerprint = None
                else:
                    _GLOBAL_RESOLVER.fingerprint = None
                tp = _GLOBAL_RESOLVER.taste_profile
                if tp and not tp.is_empty():
                    has_fe_pref = any(k.startswith(("frontend.", "ui.")) for k in tp.preferred_skills)
                    has_be_pref = any(
                        k.startswith(("backend.", "db.", "api.", "security.blockchain", "systems."))
                        for k in tp.preferred_skills
                    )
                    _GLOBAL_RESOLVER._is_fullstack_from_taste = has_fe_pref and has_be_pref
                else:
                    _GLOBAL_RESOLVER._is_fullstack_from_taste = False
                from taxonomy.efficacy import EfficacyTracker
                try:
                    _GLOBAL_RESOLVER.efficacy_tracker = EfficacyTracker(workspace_root=resolved_ws)
                except Exception:
                    _GLOBAL_RESOLVER.efficacy_tracker = None
            elif _GLOBAL_RESOLVER.efficacy_tracker and hasattr(_GLOBAL_RESOLVER.efficacy_tracker, "refresh_if_modified"):
                _GLOBAL_RESOLVER.efficacy_tracker.refresh_if_modified()

        res = _GLOBAL_RESOLVER.resolve(
            prompt,
            force_route=force_route,
            phase=phase,
            prefer=prefer,
            record_attribution=record_attribution,
            enable_triad=enable_triad,
            shadow_mode=shadow_mode,
            touched_files=touched_files,
            error_text=error_text,
            git_diff=git_diff,
        )

        # Persistent usage tracking when enabled (Antigravity hook passes record_usage=False for shortlists)
        if (
            record_usage
            and not shadow_mode
            and res.selected_skills
            and os.getenv("TAXONOMY_DISABLE_USAGE_TRACKING", "").strip().lower() not in {"1", "true", "yes"}
        ):
            try:
                from taxonomy.tracker import UsageTracker
                tracker = UsageTracker()
                tracker.record_hits([s.name for s in res.selected_skills])
            except Exception:
                pass

        return res
    except Exception as e:
        logger.error(f"Taxonomy dispatcher fail-open error: {e}", exc_info=True)
        return ResolutionResult(
            gate=GateResult(should_route=False, tier=1, reason="fail_open_exception"),
            selected_skills=[],
            category_scores={},
            total_latency_ms=0.0,
            confidence="none",
            confidence_score=0.0,
            margin=0.0,
            abstained=True,
            abstention_reason="fail_open_exception",
            shadow_mode=shadow_mode,
            shadow_skills=[],
        )
