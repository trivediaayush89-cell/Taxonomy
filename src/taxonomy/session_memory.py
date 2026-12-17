"""Multi-turn conversation state, TTL-safe turn deduplication, online shortlist learning, and Stop attribution."""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from taxonomy.indexer import get_taxonomy_home

logger = logging.getLogger("taxonomy.session_memory")

DEFAULT_DEDUP_TTL_SECONDS = 180.0
DEFAULT_REINJECT_SUPPRESS_SECONDS = 180.0
_MAX_STATE_ENTRIES = 100
_GIT_STATUS_TTL_SECONDS = 5.0

_FOLLOWUP_TRIGGER_RE = re.compile(
    r"^\s*(?:#?\d+"
    r"|(?:now|also|next|then)\s+(?:check|do|fix|run|audit|review|update|test|try|apply|cover)\b"
    r"|(?:keep\s+going|continue|go\s+ahead|do\s+(?:the\s+)?same|apply\s+(?:that|this)|"
    r"fix\s+#?\d+|pick\s+#?\d+|use\s+#?\d+|option\s+#?\d+|the\s+other\s+one))\b",
    re.IGNORECASE,
)
_IMPLICIT_FOLLOWUP_RE = re.compile(
    r"\b(?:looks\s+wrong|try\s+again|still\s+failing|still\s+broken|not\s+quite|"
    r"try\s+another\s+approach|same\s+thing\s+for|cover\s+the\s+edge\s+case|"
    r"we\s+talked\s+about|earlier\s+bug|that\s+failed)\b",
    re.IGNORECASE,
)
_NUMBERED_PICK_RE = re.compile(r"#\s*(\d+)|\b(?:option|pick|use|try|choose)\s+(\d+)\b", re.IGNORECASE)
_EXPLICIT_SKILL_PATH_RE = re.compile(r"[/\\]([a-zA-Z0-9_.:-]+)[/\\]SKILL\.md$", re.IGNORECASE)
_TEST_CMD_RE = re.compile(r"\b(?:pytest|unittest|npm\s+test|vitest|jest|cargo\s+test|forge\s+test|go\s+test|ruff|mypy|tsc)\b", re.IGNORECASE)
_GENERIC_CMD_FAILURE_RE = re.compile(
    r"(?:traceback\s+\(most\s+recent|assertionerror|modulenotfounderror|syntaxerror|typeerror|"
    r"runtimeerror|\bexception:|\bfatal\b|\bpanic:|\bfailed\b|\berror:|exit\s+code\s+[1-9]|non-zero)",
    re.IGNORECASE,
)


def _is_async_persist() -> bool:
    return os.getenv("TAXONOMY_DAEMON_ASYNC_PERSIST", "").strip().lower() in {"1", "true", "yes"}


def is_followup_prompt(prompt: str) -> bool:
    """Return True if a short prompt appears to reference prior conversation turns."""
    s = (prompt or "").strip()
    if not s or len(s) > 180:
        return False
    return bool(
        _FOLLOWUP_TRIGGER_RE.match(s)
        or _NUMBERED_PICK_RE.search(s)
        or (len(s) <= 140 and _IMPLICIT_FOLLOWUP_RE.search(s))
    )


_GIT_STATUS_LOCK = threading.Lock()
_GIT_STATUS_CACHE: Dict[str, Tuple[float, List[str]]] = {}


def get_workspace_git_modified_files(
    workspace: Optional[Path | str],
    ttl_seconds: float = _GIT_STATUS_TTL_SECONDS,
) -> List[str]:
    """Return up to 8 modified paths from git status --porcelain (5s TTL cached, fail-open)."""
    if not workspace:
        return []
    if os.getenv("PYTEST_CURRENT_TEST") and os.getenv("TAXONOMY_ENABLE_GIT_GROUNDING", "").strip().lower() not in {"1", "true", "yes"}:
        return []
    ws_path = Path(workspace)
    if not ws_path.is_dir():
        return []
    key = str(ws_path.resolve(strict=False))
    now = time.monotonic()
    with _GIT_STATUS_LOCK:
        cached = _GIT_STATUS_CACHE.get(key)
        if cached is not None and (now - cached[0]) <= ttl_seconds:
            return list(cached[1])
    files: List[str] = []
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(ws_path),
            capture_output=True,
            text=True,
            timeout=0.3,
        )
        if proc.returncode == 0 and proc.stdout:
            for raw_ln in proc.stdout.splitlines():
                if len(raw_ln) >= 4:
                    rel = raw_ln[3:].strip().strip('"')
                    if " -> " in rel:
                        rel = rel.split(" -> ", 1)[1].strip().strip('"')
                    if rel and rel not in files:
                        files.append(rel)
                    if len(files) >= 8:
                        break
    except Exception:
        files = []
    with _GIT_STATUS_LOCK:
        if len(_GIT_STATUS_CACHE) >= 32:
            _GIT_STATUS_CACHE.clear()
        _GIT_STATUS_CACHE[key] = (now, list(files))
    return files


def get_hook_state_path() -> Path:
    """Resolve rolling hook state path, keeping pytest runs strictly isolated unless overridden."""
    override = os.getenv("TAXONOMY_HOOK_STATE_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    if os.getenv("PYTEST_CURRENT_TEST"):
        return Path(tempfile.gettempdir()) / "taxonomy_pytest_hook_state.json"
    return Path("~/.gemini/antigravity/taxonomy_hook_state.json").expanduser()


_STATE_LOCK = threading.Lock()
_MEM_STATE_CACHE: Dict[Path, Dict[str, Dict[str, Any]]] = {}
_DIRTY_STATE_PATHS: Set[Path] = set()
_FLUSH_TIMER: Optional[threading.Timer] = None


def _read_state_file_disk(state_path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        if not state_path.is_file():
            return {}
        data = json.loads(state_path.read_text(encoding="utf-8"))
        convs = data.get("conversations", {}) if isinstance(data, dict) else {}
        return dict(convs) if isinstance(convs, dict) else {}
    except Exception:
        return {}


def _write_state_file_disk(state_path: Path, conversations: Dict[str, Dict[str, Any]]) -> None:
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_name(f"{state_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text(
            json.dumps({"version": 2, "conversations": conversations}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, state_path)
    except Exception:
        pass


def flush_pending_state() -> None:
    """Synchronously flush any buffered async state writes to disk."""
    global _FLUSH_TIMER
    to_write: List[Tuple[Path, Dict[str, Dict[str, Any]]]] = []
    with _STATE_LOCK:
        if _FLUSH_TIMER is not None:
            _FLUSH_TIMER.cancel()
            _FLUSH_TIMER = None
        if not _DIRTY_STATE_PATHS:
            return
        for path in list(_DIRTY_STATE_PATHS):
            cached = _MEM_STATE_CACHE.get(path)
            if cached is not None:
                to_write.append((path, dict(cached)))
        _DIRTY_STATE_PATHS.clear()
    for path, snapshot in to_write:
        _write_state_file_disk(path, snapshot)


atexit.register(flush_pending_state)


def _schedule_flush() -> None:
    global _FLUSH_TIMER
    if _FLUSH_TIMER is not None:
        return
    timer = threading.Timer(0.5, flush_pending_state)
    timer.daemon = True
    _FLUSH_TIMER = timer
    timer.start()


def _load_state_file(state_path: Path) -> Dict[str, Dict[str, Any]]:
    if _is_async_persist():
        resolved = state_path.resolve()
        cached = _MEM_STATE_CACHE.get(resolved)
        if cached is not None:
            return dict(cached)
        loaded = _read_state_file_disk(state_path)
        _MEM_STATE_CACHE[resolved] = loaded
        return dict(loaded)
    return _read_state_file_disk(state_path)


def _save_state_file(state_path: Path, conversations: Dict[str, Dict[str, Any]]) -> None:
    if len(conversations) > _MAX_STATE_ENTRIES:
        ordered = sorted(
            conversations.items(),
            key=lambda kv: float(kv[1].get("ts", 0.0)) if isinstance(kv[1], dict) else 0.0,
            reverse=True,
        )[:_MAX_STATE_ENTRIES]
        conversations = dict(ordered)

    if _is_async_persist():
        resolved = state_path.resolve()
        _MEM_STATE_CACHE[resolved] = dict(conversations)
        _DIRTY_STATE_PATHS.add(resolved)
        _schedule_flush()
        return

    _write_state_file_disk(state_path, conversations)


def check_and_record_turn_dedup(
    conv_id: str,
    prompt: str,
    turn_id: Optional[str] = None,
    state_path: Optional[Path] = None,
    ttl_seconds: float = DEFAULT_DEDUP_TTL_SECONDS,
) -> bool:
    """Return True if this invocation is a duplicate turn to skip; otherwise record & return False.

    Dedup is step-aware when `turn_id` is supplied, and Stop-aware: once a turn completes
    (`turn_completed=True` recorded in `handle_stop`), identical prompts (e.g. re-running
    `/code-review` after edits) execute immediately without waiting for TTL expiry.
    """
    if not conv_id:
        return False

    path = state_path or get_hook_state_path()
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    now = time.time()

    with _STATE_LOCK:
        state = _load_state_file(path)
        prev = state.get(conv_id)
        if isinstance(prev, dict) and not prev.get("turn_completed", False):
            prev_turn = prev.get("turn_id")
            if turn_id and prev_turn:
                if str(prev_turn) == str(turn_id):
                    return True
            elif prev.get("prompt_hash") == prompt_hash:
                age = now - float(prev.get("ts", 0.0))
                if 0.0 <= age <= ttl_seconds:
                    return True

        entry = dict(prev) if isinstance(prev, dict) else {}
        entry["prompt_hash"] = prompt_hash
        entry["ts"] = now
        entry["turn_completed"] = False
        if turn_id:
            entry["turn_id"] = str(turn_id)
        state[conv_id] = entry
        _save_state_file(path, state)
    return False


def get_conversation_context(
    conv_id: str,
    state_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read persisted multi-turn context for `conversationId`."""
    if not conv_id:
        return {}
    path = state_path or get_hook_state_path()
    with _STATE_LOCK:
        state = _load_state_file(path)
        entry = state.get(conv_id)
        return dict(entry) if isinstance(entry, dict) else {}


def augment_followup_prompt(
    conv_id: str,
    prompt: str,
    prefers: List[str],
    state_path: Optional[Path] = None,
    workspace_root: Optional[Path | str] = None,
) -> Tuple[str, List[str], Optional[List[str]], Optional[str], Set[str]]:
    """Ground short conversational follow-ups with recent active skills, files, git status, and errors.

    Returns:
        (effective_prompt, updated_prefers, extra_touched_files, extra_error_text, recently_injected_skills)
    """
    git_files = get_workspace_git_modified_files(workspace_root)
    if not conv_id:
        return prompt, list(prefers), (git_files or None), None, set()

    ctx = get_conversation_context(conv_id, state_path=state_path)
    if not ctx:
        return prompt, list(prefers), (git_files or None), None, set()

    now = time.time()
    injected_map = ctx.get("injected_skills_ts", {})
    recently_injected: Set[str] = set()
    if isinstance(injected_map, dict):
        for sk_name, ts_val in injected_map.items():
            if isinstance(ts_val, (int, float)) and (now - float(ts_val)) <= DEFAULT_REINJECT_SUPPRESS_SECONDS:
                recently_injected.add(str(sk_name))

    updated_prefers = list(prefers)
    last_shortlist = ctx.get("last_shortlist") or []
    active_skills = ctx.get("active_skills") or []
    recent_files: List[str] = []
    for f in [*(ctx.get("recent_files") or []), *git_files]:
        s_f = str(f).strip()
        if s_f and s_f not in recent_files:
            recent_files.append(s_f)
    recent_files = recent_files[-8:]
    recent_error = ctx.get("recent_error_text") or None
    recent_intents = ctx.get("recent_intents") or []

    # Check explicit numbered choice against last shortlist (e.g. "fix #2", "#1", "use option 2")
    m_num = re.search(r"#\s*(\d+)|\b(?:option|pick|use|try|choose)\s+(\d+)\b", prompt.strip(), re.IGNORECASE)
    if m_num and last_shortlist:
        idx_raw = m_num.group(1) or m_num.group(2)
        idx = int(idx_raw) - 1
        if 0 <= idx < len(last_shortlist):
            picked = str(last_shortlist[idx])
            if picked not in updated_prefers:
                updated_prefers.append(picked)

    # Check explicit or implicit iterative follow-up ("now check auth.py too", "looks wrong, try again", etc.)
    stripped_p = prompt.strip()
    is_explicit_fu = len(stripped_p) <= 180 and bool(_FOLLOWUP_TRIGGER_RE.match(stripped_p))
    is_implicit_fu = len(stripped_p) <= 140 and bool(_IMPLICIT_FOLLOWUP_RE.search(stripped_p))
    effective_prompt = prompt
    if is_explicit_fu or is_implicit_fu:
        if active_skills and not updated_prefers:
            updated_prefers.extend(str(s) for s in active_skills[:2] if str(s) not in updated_prefers)
        ctx_parts: List[str] = []
        if recent_intents:
            ctx_parts.append(str(recent_intents[-1])[:140])
        if is_implicit_fu and recent_error:
            ctx_parts.append(str(recent_error)[:140])
        if ctx_parts:
            effective_prompt = f"{prompt} (context: {' | '.join(ctx_parts)})"

    return (
        effective_prompt,
        updated_prefers,
        recent_files or None,
        str(recent_error) if recent_error else None,
        recently_injected,
    )


def record_pre_invocation_outcome(
    conv_id: str,
    prompt: str,
    dispatch_mode: str,
    selected_skills: List[str],
    shortlist_names: Optional[List[str]] = None,
    attribution_id: Optional[str] = None,
    workspace_root: Optional[str] = None,
    state_path: Optional[Path] = None,
) -> None:
    """Persist multi-turn skill state & open shortlist/attribution metadata after PreInvocation."""
    if not conv_id:
        return
    path = state_path or get_hook_state_path()
    now = time.time()

    with _STATE_LOCK:
        state = _load_state_file(path)
        entry = dict(state.get(conv_id, {})) if isinstance(state.get(conv_id), dict) else {}

        entry["ts"] = now
        if workspace_root:
            entry["workspace"] = workspace_root
        if dispatch_mode == "direct" and selected_skills:
            entry["active_skills"] = list(selected_skills[:5])
            injected_ts = dict(entry.get("injected_skills_ts", {}))
            for name in selected_skills:
                injected_ts[name] = now
            entry["injected_skills_ts"] = injected_ts
            entry["last_shortlist"] = []
        elif dispatch_mode == "shortlist" and shortlist_names:
            entry["last_shortlist"] = list(shortlist_names[:5])
            entry["last_shortlist_prompt"] = prompt[:300]

        if dispatch_mode != "abstain":
            intents = list(entry.get("recent_intents", []))
            clean_p = " ".join(prompt.strip().split())[:160]
            if clean_p and (not intents or intents[-1] != clean_p):
                intents.append(clean_p)
            entry["recent_intents"] = intents[-3:]

        if attribution_id:
            entry["open_attribution_id"] = attribution_id

        state[conv_id] = entry
        _save_state_file(path, state)


def _online_pref_db_path() -> Path:
    if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("TAXONOMY_HOME"):
        return Path(tempfile.gettempdir()) / "taxonomy_pytest_semantic_brain.sqlite"
    return get_taxonomy_home() / "cache" / "semantic_brain.sqlite"


def log_online_preference_triplet(
    conv_id: str,
    prompt: str,
    chosen_skill: str,
    skipped_skills: List[str],
    db_path: Optional[Path] = None,
    shortlist_order: Optional[List[str]] = None,
) -> None:
    """Store `(prompt, chosen_skill, skipped_skills)` triplet & update Bradley-Terry + residual centroids."""
    if not chosen_skill:
        return
    target = db_path or _online_pref_db_path()
    prompt_vec = None
    try:
        if prompt:
            from taxonomy.semantic_brain import _GLOBAL_BRAIN
            if _GLOBAL_BRAIN is not None:
                prompt_vec = _GLOBAL_BRAIN._query_vec_cache.get(prompt[:900])
    except Exception:
        prompt_vec = None

    try:
        from taxonomy.online_learning import OnlinePreferenceEngine
        OnlinePreferenceEngine(db_path=target).record_adoption_update(
            conv_id=conv_id,
            prompt=prompt,
            chosen_skill=chosen_skill,
            skipped_skills=skipped_skills,
            shortlist_order=shortlist_order,
            prompt_vec=prompt_vec,
        )
    except Exception as exc:
        logger.debug(f"Online preference log skipped: {exc}")


def handle_post_tool_use(
    payload: Dict[str, Any],
    state_path: Optional[Path] = None,
    pref_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Observe PostToolUse events: SKILL.md adoption from shortlists, edited files, and test outcomes."""
    conv_id = str(payload.get("conversationId") or payload.get("conversation_id") or "").strip()
    tool_name = str(payload.get("toolName") or payload.get("tool_name") or payload.get("name") or "").lower()
    tool_input = payload.get("toolInput") or payload.get("tool_input") or payload.get("arguments") or {}
    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except Exception:
            tool_input = {"raw": tool_input}
    if not isinstance(tool_input, dict):
        tool_input = {}

    raw_resp = (
        payload.get("toolOutput")
        or payload.get("tool_output")
        or payload.get("toolResponse")
        or payload.get("tool_response")
        or payload.get("result")
        or ""
    )
    exit_code = payload.get("exitCode", payload.get("exit_code"))
    is_err = bool(payload.get("isError") or payload.get("is_error"))
    if isinstance(raw_resp, dict):
        if exit_code is None:
            exit_code = raw_resp.get("exitCode", raw_resp.get("exit_code"))
        is_err = is_err or bool(raw_resp.get("isError") or raw_resp.get("is_error"))
        extracted = (
            raw_resp.get("output")
            or raw_resp.get("stderr")
            or raw_resp.get("stdout")
            or raw_resp.get("error")
        )
        if extracted is not None:
            tool_output = str(extracted)
        else:
            try:
                tool_output = json.dumps(raw_resp)
            except Exception:
                tool_output = str(raw_resp)
    else:
        tool_output = raw_resp if isinstance(raw_resp, str) else str(raw_resp)

    actions: List[str] = []
    path_arg = str(
        tool_input.get("Path")
        or tool_input.get("path")
        or tool_input.get("file_path")
        or tool_input.get("TargetFile")
        or ""
    ).strip()

    sp = state_path or get_hook_state_path()

    # 1. SKILL.md read adoption from active shortlist -> free supervised preference triplet!
    if "read" in tool_name and path_arg:
        m = _EXPLICIT_SKILL_PATH_RE.search(path_arg.replace("\\", "/"))
        if m:
            read_skill = m.group(1).strip()
            with _STATE_LOCK:
                state = _load_state_file(sp)
                entry = dict(state.get(conv_id, {})) if conv_id else {}
                shortlist = [str(s) for s in (entry.get("last_shortlist") or [])]
                sl_prompt = str(entry.get("last_shortlist_prompt") or "")
                # Match exact name or suffix after pack prefix (e.g. mstack:code-review -> code-review)
                matched_skill = next(
                    (
                        s for s in shortlist
                        if s == read_skill or s.split(":", 1)[-1] == read_skill or s.endswith(f"-{read_skill}")
                    ),
                    read_skill,
                )
                read_list = list(entry.get("recent_read_skills", []))
                if matched_skill not in read_list:
                    read_list.append(matched_skill)
                if conv_id:
                    entry["recent_read_skills"] = read_list[-10:]
                    active = list(entry.get("active_skills", []))
                    if matched_skill not in active:
                        active.append(matched_skill)
                    entry["active_skills"] = active[-5:]
                    entry["injected_skills_ts"] = {
                        **entry.get("injected_skills_ts", {}),
                        matched_skill: time.time(),
                    }
                    state[conv_id] = entry
                    _save_state_file(sp, state)

            if shortlist and any(s == matched_skill for s in shortlist):
                skipped = [s for s in shortlist if s != matched_skill]
                log_online_preference_triplet(
                    conv_id=conv_id,
                    prompt=sl_prompt,
                    chosen_skill=matched_skill,
                    skipped_skills=skipped,
                    db_path=pref_db_path,
                    shortlist_order=shortlist,
                )
                actions.append(f"recorded_shortlist_adoption:{matched_skill}")

                # Also open an EfficacyTracker attribution session for the actually adopted shortlist skill
                enable_attr = not bool(os.getenv("PYTEST_CURRENT_TEST")) or (
                    os.getenv("TAXONOMY_ENABLE_ATTRIBUTION", "").strip().lower() in {"1", "true", "yes"}
                )
                if enable_attr and conv_id:
                    try:
                        ws_val: Optional[str] = None
                        with _STATE_LOCK:
                            st_cur = _load_state_file(sp)
                            ent_cur = dict(st_cur.get(conv_id, {}))
                            ws_val = ent_cur.get("workspace")
                            has_open_attr = bool(ent_cur.get("open_attribution_id"))
                        if not has_open_attr:
                            from taxonomy.efficacy import EfficacyTracker
                            tracker = EfficacyTracker(workspace_root=Path(ws_val) if ws_val else None)
                            sess = tracker.start_session(
                                skills=[matched_skill],
                                prompt=sl_prompt or f"Adopted {matched_skill} from shortlist",
                                workspace_root=Path(ws_val) if ws_val else None,
                                skill_weights={matched_skill: 1.0},
                            )
                            with _STATE_LOCK:
                                st_cur = _load_state_file(sp)
                                ent_cur = dict(st_cur.get(conv_id, {}))
                                ent_cur["open_attribution_id"] = sess.session_id
                                st_cur[conv_id] = ent_cur
                                _save_state_file(sp, st_cur)
                            actions.append(f"opened_efficacy_session:{sess.session_id}")
                    except Exception as exc:
                        logger.debug(f"Shortlist adoption efficacy start skipped: {exc}")

    # 2. Track touched source files across writes/edits
    if any(k in tool_name for k in ("write", "edit", "replace", "multi_replace")) and path_arg and conv_id:
        if not path_arg.replace("\\", "/").endswith("/SKILL.md"):
            with _STATE_LOCK:
                state = _load_state_file(sp)
                entry = dict(state.get(conv_id, {}))
                files = list(entry.get("recent_files", []))
                if path_arg not in files:
                    files.append(path_arg)
                entry["recent_files"] = files[-8:]
                state[conv_id] = entry
                _save_state_file(sp, state)
            actions.append("tracked_touched_file")

    # 3. Track command test outcomes and generic shell failure errors for follow-ups & Stop verification
    cmd_str = str(tool_input.get("CommandLine") or tool_input.get("command") or "")
    if any(k in tool_name for k in ("run", "command", "bash", "shell", "exec", "terminal")) and cmd_str and conv_id:
        is_test_cmd = bool(_TEST_CMD_RE.search(cmd_str))
        failed = (
            bool(_GENERIC_CMD_FAILURE_RE.search(tool_output))
            or is_err
            or (isinstance(exit_code, int) and exit_code != 0)
        )
        if is_test_cmd or failed:
            with _STATE_LOCK:
                state = _load_state_file(sp)
                entry = dict(state.get(conv_id, {}))
                if failed:
                    err_snip = tool_output.strip()[-400:]
                    entry["recent_error_text"] = err_snip
                    if err_snip:
                        prev_errs = [str(e) for e in (entry.get("recent_errors") or []) if e]
                        if err_snip not in prev_errs:
                            prev_errs.append(err_snip)
                        entry["recent_errors"] = prev_errs[-5:]
                    if is_test_cmd:
                        entry["last_test_passed"] = False
                elif is_test_cmd:
                    entry.pop("recent_error_text", None)
                    entry["recent_errors"] = []
                    entry["last_test_passed"] = True
                state[conv_id] = entry
                _save_state_file(sp, state)
            if is_test_cmd:
                actions.append("tracked_test_fail" if failed else "tracked_test_pass")
            elif failed:
                actions.append("tracked_command_error")

    return {"ok": True, "actions": actions}


def handle_stop(
    payload: Dict[str, Any],
    state_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Close and auto-evaluate open EfficacyTracker sessions on Antigravity Stop hook."""
    conv_id = str(payload.get("conversationId") or payload.get("conversation_id") or "").strip()
    sp = state_path or get_hook_state_path()

    ws = payload.get("workspace") or payload.get("cwd")
    ws_paths = payload.get("workspacePaths")
    if not ws and isinstance(ws_paths, list) and ws_paths:
        ws = str(ws_paths[0]).strip() or None

    attribution_id: Optional[str] = None
    last_test_passed: Optional[bool] = None
    recent_files: List[str] = []

    if conv_id:
        with _STATE_LOCK:
            state = _load_state_file(sp)
            raw_entry = state.get(conv_id)
            entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}
            attribution_id = entry.pop("open_attribution_id", None)
            last_test_passed = entry.get("last_test_passed")
            recent_files = [str(f) for f in (entry.get("recent_files") or []) if f]
            if not ws and entry.get("workspace"):
                ws = str(entry["workspace"])
            entry["turn_completed"] = True
            state[conv_id] = entry
            _save_state_file(sp, state)

    if not attribution_id:
        return {"ok": True, "evaluated": False, "reason": "no_open_session"}

    try:
        from taxonomy.efficacy import EfficacyTracker
        tracker = EfficacyTracker(workspace_root=Path(ws) if ws else None)
        eval_res = tracker.evaluate_session(
            session_id=attribution_id,
            test_passed=last_test_passed,
            files_touched=recent_files or None,
        )
        return {"ok": True, "evaluated": bool(eval_res), "session_id": attribution_id}
    except Exception as exc:
        logger.debug(f"Stop efficacy close skipped: {exc}")
        return {"ok": True, "evaluated": False, "reason": str(exc)}
