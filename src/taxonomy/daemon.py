"""Warm loopback HTTP sidecar daemon keeping compiled catalog + ONNX semantic models hot in RAM."""

from __future__ import annotations

import os

# Prevent OpenBLAS/MKL CPU thread spin-locking on small matrix ops in daemon workers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger("taxonomy.daemon")

DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 47824


def _resolve_daemon_home() -> Path:
    override = os.getenv("TAXONOMY_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path("~/.gemini/taxonomy").expanduser()


def get_daemon_state_path() -> Path:
    override = os.getenv("TAXONOMY_DAEMON_STATE_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return _resolve_daemon_home() / "daemon.json"


def _read_daemon_info(state_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = state_path or get_daemon_state_path()
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_daemon_info(info: Dict[str, Any], state_path: Optional[Path] = None) -> None:
    path = state_path or get_daemon_state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        pass


def _remove_daemon_info(state_path: Optional[Path] = None) -> None:
    path = state_path or get_daemon_state_path()
    try:
        if path.is_file():
            path.unlink()
    except OSError:
        pass


def _warm_runtime() -> Dict[str, Any]:
    """Initialize global dispatcher, compiled snapshot, and cached ONNX neural models in RAM."""
    t0 = time.perf_counter()
    from taxonomy import hook as _hook_mod

    if _hook_mod._GLOBAL_INDEXER is None or _hook_mod._GLOBAL_RESOLVER is None:
        _hook_mod.init_dispatcher(max_skills=3)
    else:
        _hook_mod._GLOBAL_INDEXER.scan(force=False)

    resolver = _hook_mod._GLOBAL_RESOLVER
    indexer = _hook_mod._GLOBAL_INDEXER
    brain_ready = False
    reranker_ready = False
    nli_ready = False
    facets_count = 0
    clusters_count = 0

    if resolver and resolver.semantic_provider is not None and indexer is not None:
        brain = resolver.semantic_provider
        if getattr(brain, "supports_hybrid", False):
            try:
                brain_ready = bool(
                    brain.ensure_catalog_indexed(
                        indexer.all_skills,
                        catalog_hash=resolver.get_catalog_hash(),
                    )
                )
                reranker_ready = brain._get_reranker() is not None
                stats = brain.get_index_stats() if hasattr(brain, "get_index_stats") else {}
                facets_count = int(stats.get("pos_facets", 0)) + int(stats.get("neg_facets", 0))
                clusters_count = int(stats.get("clusters", 0))
            except Exception as exc:
                logger.debug(f"Semantic brain warmup warning: {exc}")

    if resolver is not None and getattr(resolver, "_neural_triage", None) is None:
        try:
            from taxonomy.neural_triage import NeuralTriageEngine
            resolver._neural_triage = NeuralTriageEngine()
            if resolver._neural_triage.nli is not None:
                nli_ready = bool(resolver._neural_triage.nli.is_available())
        except Exception as exc:
            logger.debug(f"Neural triage warmup warning: {exc}")

    return {
        "brain_version": "v2",
        "skills": len(indexer.all_skills) if indexer else 0,
        "semantic_brain": brain_ready,
        "reranker": reranker_ready,
        "nli_verifier": nli_ready,
        "facets": facets_count,
        "clusters": clusters_count,
        "warmup_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _dispatch_event_in_process(event: str, payload: Dict[str, Any]) -> str:
    ev = (event or "pre-invocation").strip().lower()
    if ev in ("pre-invocation", "pre_invocation", "pre"):
        from taxonomy.antigravity_hook import run_hook
        return run_hook(raw_stdin=json.dumps(payload), bypass_daemon=True)
    if ev in ("post-tool", "post_tool", "post-tool-use", "post_tool_use", "posttooluse"):
        from taxonomy.session_memory import handle_post_tool_use
        return json.dumps(handle_post_tool_use(payload))
    if ev == "stop":
        from taxonomy.session_memory import handle_stop
        return json.dumps(handle_stop(payload))
    return "{}"


def create_daemon_server(
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    state_path: Optional[Path] = None,
) -> HTTPServer:
    """Create a bound loopback HTTP server with pre-warmed runtime state."""
    from taxonomy.security import validate_loopback_host
    validate_loopback_host(host)
    warm_stats = _warm_runtime()
    started_at = time.time()
    exec_lock = threading.Lock()

    def _flush_runtime_state() -> None:
        try:
            from taxonomy.session_memory import flush_pending_state
            flush_pending_state()
        except Exception:
            pass
        try:
            from taxonomy.telemetry import telemetry as _telemetry_singleton
            _telemetry_singleton.flush()
        except Exception:
            pass

    class TaxonomyDaemonHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, body_text: str) -> None:
            raw = body_text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path == "/health":
                from taxonomy import hook as _hook_mod
                idx = _hook_mod._GLOBAL_INDEXER
                status_payload = {
                    "ok": True,
                    "pid": os.getpid(),
                    "brain_version": warm_stats.get("brain_version", "v2"),
                    "skills": len(idx.all_skills) if idx else warm_stats.get("skills", 0),
                    "semantic_brain": warm_stats.get("semantic_brain", False),
                    "reranker": warm_stats.get("reranker", False),
                    "nli_verifier": warm_stats.get("nli_verifier", False),
                    "facets": warm_stats.get("facets", 0),
                    "clusters": warm_stats.get("clusters", 0),
                    "warmup_ms": warm_stats.get("warmup_ms", 0.0),
                    "uptime_s": round(time.time() - started_at, 2),
                }
                self._send_json(200, json.dumps(status_payload))
            else:
                self._send_json(404, '{"error": "not_found"}')

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                content_len = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                content_len = 0
            if content_len > 2 * 1024 * 1024:
                self._send_json(413, '{"error": "payload_too_large"}')
                return

            raw_body = self.rfile.read(content_len).decode("utf-8", errors="replace") if content_len > 0 else "{}"

            if parsed.path == "/shutdown":
                _flush_runtime_state()
                self._send_json(200, '{"ok": true, "shutting_down": true}')
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            if parsed.path != "/hook":
                self._send_json(404, '{"error": "not_found"}')
                return

            try:
                req = json.loads(raw_body)
            except Exception:
                self._send_json(200, "{}")
                return

            if not isinstance(req, dict):
                self._send_json(200, "{}")
                return

            query_event = qs.get("event", [None])[0]
            event = str(query_event or req.get("event") or "pre-invocation")
            payload = req.get("payload")
            if not isinstance(payload, dict):
                payload = req

            try:
                with exec_lock:
                    resp_json = _dispatch_event_in_process(event, payload)
                self._send_json(200, resp_json or "{}")
            except Exception as exc:
                logger.debug(f"Daemon hook error: {exc}")
                self._send_json(200, "{}")

    class _TaxonomyHTTPServer(HTTPServer):
        request_queue_size = 64
        allow_reuse_address = True

    server = _TaxonomyHTTPServer((host, port), TaxonomyDaemonHandler)
    actual_port = server.server_address[1]
    _write_daemon_info(
        {
            "pid": os.getpid(),
            "host": host,
            "port": actual_port,
            "started_at": started_at,
            "warmup": warm_stats,
        },
        state_path=state_path,
    )
    return server


def serve_daemon(
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    state_path: Optional[Path] = None,
) -> None:
    """Run the warm loopback daemon synchronously until interrupted or shut down."""
    os.environ["TAXONOMY_DAEMON_ASYNC_PERSIST"] = "1"
    winmm = None
    if os.name == "nt":
        try:
            import ctypes
            winmm = ctypes.WinDLL("winmm")
            winmm.timeBeginPeriod(1)
        except Exception:
            winmm = None
    server = create_daemon_server(host=host, port=port, state_path=state_path)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if winmm is not None:
            try:
                winmm.timeEndPeriod(1)
            except Exception:
                pass
        try:
            from taxonomy.session_memory import flush_pending_state
            flush_pending_state()
        except Exception:
            pass
        try:
            from taxonomy.telemetry import telemetry as _telemetry_singleton
            _telemetry_singleton.flush()
        except Exception:
            pass
        _remove_daemon_info(state_path=state_path)


def daemon_status(
    host: str = DEFAULT_DAEMON_HOST,
    port: Optional[int] = None,
    state_path: Optional[Path] = None,
    timeout_s: float = 0.25,
) -> Dict[str, Any]:
    """Query `/health` on the configured or state-recorded loopback port."""
    info = _read_daemon_info(state_path=state_path)
    target_host = str((info or {}).get("host") or host)
    target_port = int(port if port is not None else ((info or {}).get("port") or os.getenv("TAXONOMY_DAEMON_PORT", DEFAULT_DAEMON_PORT)))
    url = f"http://{target_host}:{target_port}/health"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                data["running"] = True
                data["host"] = target_host
                data["port"] = target_port
                return data
    except Exception:
        pass
    return {"ok": False, "running": False, "host": target_host, "port": target_port}


def start_daemon_background(
    host: str = DEFAULT_DAEMON_HOST,
    port: Optional[int] = None,
    wait_ready_s: float = 15.0,
    state_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ensure the detached loopback daemon is running and warmed; fail open with status dict."""
    from taxonomy.indexer import get_taxonomy_home
    from taxonomy.security import validate_loopback_host
    validate_loopback_host(host)
    target_port = int(port if port is not None else os.getenv("TAXONOMY_DAEMON_PORT", DEFAULT_DAEMON_PORT))

    cur = daemon_status(host=host, port=target_port, state_path=state_path)
    if cur.get("running"):
        return cur

    log_path = get_taxonomy_home() / "daemon.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "taxonomy.daemon",
        "--serve",
        "--host",
        host,
        "--port",
        str(target_port),
    ]
    env = os.environ.copy()
    if state_path is not None:
        env["TAXONOMY_DAEMON_STATE_PATH"] = str(state_path)

    creationflags = 0
    popen_kwargs: Dict[str, Any] = {}
    if os.name == "nt":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    with open(log_path, "ab") as log_f:
        if os.name == "nt":
            breakaway_flag = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
            try:
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=log_f,
                    close_fds=True,
                    env=env,
                    creationflags=creationflags | breakaway_flag,
                )
            except OSError:
                subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=log_f,
                    close_fds=True,
                    env=env,
                    **popen_kwargs,
                )
        else:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                close_fds=True,
                env=env,
                **popen_kwargs,
            )

    deadline = time.perf_counter() + wait_ready_s
    while time.perf_counter() < deadline:
        st = daemon_status(host=host, port=target_port, state_path=state_path, timeout_s=0.3)
        if st.get("running"):
            return st
        time.sleep(0.15)
    return daemon_status(host=host, port=target_port, state_path=state_path)


def stop_daemon(
    host: str = DEFAULT_DAEMON_HOST,
    port: Optional[int] = None,
    state_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Gracefully shut down a running loopback daemon via `/shutdown`, falling back to PID kill."""
    info = _read_daemon_info(state_path=state_path)
    st = daemon_status(host=host, port=port, state_path=state_path)
    if not st.get("running"):
        _remove_daemon_info(state_path=state_path)
        return {"ok": True, "stopped": False, "reason": "not_running"}

    target_host = st["host"]
    target_port = st["port"]
    url = f"http://{target_host}:{target_port}/shutdown"
    try:
        req = urllib.request.Request(url, data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            if resp.status == 200:
                _remove_daemon_info(state_path=state_path)
                return {"ok": True, "stopped": True, "method": "http"}
    except Exception:
        pass

    pid = (info or {}).get("pid") or st.get("pid")
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, signal.SIGTERM)
            _remove_daemon_info(state_path=state_path)
            return {"ok": True, "stopped": True, "method": "sigterm"}
        except OSError:
            pass

    return {"ok": False, "stopped": False, "reason": "shutdown_failed"}


def try_forward_to_daemon(
    event: str,
    payload: Dict[str, Any],
    timeout_s: float = 0.35,
    state_path: Optional[Path] = None,
) -> Optional[str]:
    """Forward a hook invocation to the warm loopback daemon if active, else return None to fail open."""
    if os.getenv("TAXONOMY_DISABLE_DAEMON", "").strip().lower() in {"1", "true", "yes"}:
        return None
    if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("TAXONOMY_DAEMON_IN_TEST"):
        return None

    info = _read_daemon_info(state_path=state_path)
    if not info:
        return None
    host = str(info.get("host") or DEFAULT_DAEMON_HOST)
    port = info.get("port")
    if not isinstance(port, int) or port <= 0:
        return None

    url = f"http://{host}:{port}/hook"
    body = json.dumps({"event": event, "payload": payload}).encode("utf-8")
    try:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Taxonomy warm loopback daemon")
    parser.add_argument("--serve", action="store_true", help="Run daemon foreground server")
    parser.add_argument("--host", type=str, default=DEFAULT_DAEMON_HOST)
    parser.add_argument("--port", type=int, default=int(os.getenv("TAXONOMY_DAEMON_PORT", DEFAULT_DAEMON_PORT)))
    args = parser.parse_args()
    if args.serve:
        serve_daemon(host=args.host, port=args.port)
    else:
        print(json.dumps(daemon_status(host=args.host, port=args.port), indent=2))


if __name__ == "__main__":
    main()
