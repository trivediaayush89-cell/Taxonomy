"""Cross-process OS file locking and Windows-safe atomic file replacement.

Provides mutual exclusion across both threads (within one Python process via a
per-path ``threading.RLock``) and independent OS processes (across CLI hooks,
background subagents, and parallel processes via ``msvcrt.locking`` on Windows
or ``fcntl.flock`` on POSIX using a sidecar ``.lock`` file).

Why a sidecar lock file:
On Windows, holding an open file descriptor on the target JSON file causes
``os.replace(tmp, target)`` to fail with ``PermissionError`` (WinError 32).
Locking a dedicated ``<target>.lock`` sidecar avoids sharing-violation errors
while serializing concurrent read-modify-write cycles across processes.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import random
import threading
import time
from typing import Dict, Iterator, Tuple

if os.name == "nt":
    import msvcrt
else:
    import fcntl


_REGISTRY_GUARD = threading.Lock()
_THREAD_LOCKS: Dict[str, threading.RLock] = {}
# Tracks re-entrant acquisition depth per (resolved_lock_path, thread_ident)
_REENTRY_DEPTH: Dict[Tuple[str, int], int] = {}


def _get_thread_rlock(lock_key: str) -> threading.RLock:
    """Return a stable per-path RLock within the current process."""
    with _REGISTRY_GUARD:
        lock = _THREAD_LOCKS.get(lock_key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[lock_key] = lock
        return lock


def _lock_file_descriptor(fd: int, lock_path: Path, timeout_s: float) -> None:
    """Acquire non-blocking OS lock with jittered backoff until timeout_s."""
    deadline = time.monotonic() + max(0.0, timeout_s)

    attempt = 0
    while True:
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as exc:
            # Windows: EACCES / PermissionError when region is already locked
            # POSIX: EAGAIN / EWOULDBLOCK / EACCES when flock cannot be taken immediately
            retryable = exc.errno in (
                errno.EACCES,
                errno.EAGAIN,
                getattr(errno, "EWOULDBLOCK", errno.EAGAIN),
            ) or isinstance(exc, (BlockingIOError, PermissionError))
            if not retryable:
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {timeout_s:.2f}s waiting for cross-process lock on '{lock_path}'"
                ) from exc
            backoff = min(0.02, 0.002 * (1.25 ** min(attempt, 10))) + random.uniform(0.001, 0.006)
            time.sleep(min(backoff, remaining))
            attempt += 1


def _unlock_file_descriptor(fd: int) -> None:
    """Release OS lock held on fd cleanly."""
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def cross_process_lock(target_path: Path | str, timeout_s: float = 10.0) -> Iterator[Path]:
    """Serialize read-modify-write cycles across threads and OS processes.

    Acquires:
    1. A process-local reentrant ``threading.RLock`` keyed by resolved sidecar path.
    2. An OS-level file lock (``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX)
       on ``<target_path>.lock`` when this thread's lock depth transitions from 0 -> 1.

    Nested calls on the same thread reuse the already-held OS lock without
    deadlocking or dropping the descriptor prematurely.
    """
    resolved_target = Path(target_path).resolve(strict=False)
    lock_path = resolved_target.with_name(f"{resolved_target.name}.lock")
    lock_key = str(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    rlock = _get_thread_rlock(lock_key)
    rlock.acquire()
    depth_key = (lock_key, threading.get_ident())
    fd: int | None = None
    acquired_os_lock = False
    depth_incremented = False
    try:
        current_depth = _REENTRY_DEPTH.get(depth_key, 0)
        if current_depth == 0:
            flags = os.O_CREAT | os.O_RDWR
            if hasattr(os, "O_BINARY"):
                flags |= os.O_BINARY
            fd = os.open(str(lock_path), flags, 0o666)
            _lock_file_descriptor(fd, lock_path, timeout_s=timeout_s)
            acquired_os_lock = True
        _REENTRY_DEPTH[depth_key] = current_depth + 1
        depth_incremented = True
        yield lock_path
    finally:
        if depth_incremented:
            new_depth = _REENTRY_DEPTH.get(depth_key, 1) - 1
            if new_depth <= 0:
                _REENTRY_DEPTH.pop(depth_key, None)
            else:
                _REENTRY_DEPTH[depth_key] = new_depth

        if fd is not None:
            try:
                if acquired_os_lock:
                    _unlock_file_descriptor(fd)
            except OSError:
                pass
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
        rlock.release()


def atomic_replace_with_retry(src: Path | str, dst: Path | str, retries: int = 5) -> None:
    """Replace dst with src atomically, retrying transient Windows lock contention."""
    src_path = Path(src)
    dst_path = Path(dst)
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            os.replace(str(src_path), str(dst_path))
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            retryable = isinstance(exc, PermissionError) or winerror in (5, 32) or exc.errno in (
                errno.EACCES,
                errno.EBUSY,
            )
            if not retryable or attempt == attempts - 1:
                raise
            delay = min(0.15, 0.005 * (2 ** attempt)) + random.uniform(0.001, 0.006)
            time.sleep(delay)
