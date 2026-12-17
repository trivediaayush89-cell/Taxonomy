"""Closed-Loop Online Learning: Time-Decayed Centroids, Pairwise Bradley-Terry & Shadow Eval Log."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("taxonomy.online_learning")

TAU_HALF_DAYS = 21.0
BT_STEP_SIZE = 0.25
BT_BOUND = 1.5


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def exp_time_decay(ts: float, now: Optional[float] = None, half_life_days: float = TAU_HALF_DAYS) -> float:
    """Compute exponential age decay weight in (0, 1] using half-life tau=21 days."""
    ref_now = time.time() if now is None else now
    age_days = max(0.0, (ref_now - float(ts)) / 86400.0)
    return float(2.0 ** (-age_days / max(0.1, half_life_days)))


class OnlinePreferenceEngine:
    """Maintains decayed preference triplets, residual centroids, Bradley-Terry weights & shadow eval telemetry."""

    def __init__(self, db_path: Path, model_id: str = "Qdrant/bge-small-en-v1.5-onnx-Q"):
        self.db_path = db_path
        self.model_id = model_id
        self._lock = threading.Lock()
        self._cache_sig: Optional[Tuple[int, int]] = None
        self._triplets: List[Tuple[float, str, str, List[str]]] = []
        self._bt_strengths: Dict[str, float] = {}
        self._centroids: Dict[str, Any] = {}

    @staticmethod
    def _ensure_tables(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS online_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                conversation_id TEXT,
                prompt TEXT NOT NULL,
                chosen_skill TEXT NOT NULL,
                skipped_skills TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS online_skill_centroids (
                model_id TEXT NOT NULL,
                skill_name TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL,
                sample_count REAL NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (model_id, skill_name)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS online_bt_strengths (
                skill_name TEXT PRIMARY KEY,
                strength REAL NOT NULL,
                wins REAL NOT NULL,
                losses REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS online_eval_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                conversation_id TEXT,
                chosen_skill TEXT NOT NULL,
                baseline_rank INTEGER,
                online_rank INTEGER,
                mrr_delta REAL
            )
            """
        )

    def record_adoption_update(
        self,
        conv_id: str,
        prompt: str,
        chosen_skill: str,
        skipped_skills: Sequence[str],
        shortlist_order: Optional[Sequence[str]] = None,
        prompt_vec: Optional[Any] = None,
        now: Optional[float] = None,
    ) -> None:
        """Persist shortlist adoption triplet, update Bradley-Terry + residual centroid, and log shadow MRR."""
        if not chosen_skill:
            return
        cur_now = time.time() if now is None else now
        skipped_clean = [str(s) for s in skipped_skills if s and s != chosen_skill]
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=2.0)
            with conn:
                self._ensure_tables(conn)
                # 1. Store triplet row
                conn.execute(
                    """
                    INSERT INTO online_preferences (ts, conversation_id, prompt, chosen_skill, skipped_skills)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (cur_now, conv_id, (prompt or "")[:500], chosen_skill, json.dumps(skipped_clean)),
                )

                # 2. Pairwise Bradley-Terry log-strength update
                skills_involved = [chosen_skill, *skipped_clean]
                placeholders = ",".join("?" for _ in skills_involved)
                existing_bt = {
                    str(r[0]): (float(r[1]), float(r[2]), float(r[3]))
                    for r in conn.execute(
                        f"SELECT skill_name, strength, wins, losses FROM online_bt_strengths WHERE skill_name IN ({placeholders})",
                        skills_involved,
                    ).fetchall()
                }
                w_str, w_wins, w_losses = existing_bt.get(chosen_skill, (0.0, 0.0, 0.0))
                bt_before = {n: existing_bt.get(n, (0.0, 0.0, 0.0))[0] for n in skills_involved}

                for loser in skipped_clean:
                    l_str, l_wins, l_losses = existing_bt.get(loser, (0.0, 0.0, 0.0))
                    p_win = _sigmoid(w_str - l_str)
                    grad = BT_STEP_SIZE * (1.0 - p_win)
                    w_str = max(-BT_BOUND, min(BT_BOUND, w_str + grad))
                    l_str = max(-BT_BOUND, min(BT_BOUND, l_str - (0.5 * grad)))
                    existing_bt[loser] = (l_str, l_wins, l_losses + 1.0)

                existing_bt[chosen_skill] = (w_str, w_wins + 1.0, w_losses)
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO online_bt_strengths (skill_name, strength, wins, losses, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [(k, val[0], val[1], val[2], cur_now) for k, val in existing_bt.items()],
                )

                # 3. Residual skill preference centroid EMA update (if prompt vector provided)
                if prompt_vec is not None:
                    try:
                        import numpy as np  # type: ignore
                        q_np = np.asarray(prompt_vec, dtype=np.float32).reshape(-1)
                        q_norm = float(np.linalg.norm(q_np))
                        if q_norm > 1e-12:
                            q_np = q_np / q_norm
                            row = conn.execute(
                                "SELECT dim, vec, sample_count FROM online_skill_centroids WHERE model_id = ? AND skill_name = ?",
                                (self.model_id, chosen_skill),
                            ).fetchone()
                            if row and row[1]:
                                old_dim, old_blob, old_cnt = int(row[0]), row[1], float(row[2])
                                old_vec = np.frombuffer(old_blob, dtype=np.float32, count=old_dim).copy()
                                weight = min(0.35, 1.0 / (old_cnt + 1.0))
                                new_vec = ((1.0 - weight) * old_vec) + (weight * q_np)
                                new_vec = new_vec / max(float(np.linalg.norm(new_vec)), 1e-12)
                                new_cnt = old_cnt + 1.0
                            else:
                                new_vec = q_np
                                new_cnt = 1.0
                            conn.execute(
                                """
                                INSERT OR REPLACE INTO online_skill_centroids
                                (model_id, skill_name, dim, vec, sample_count, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    self.model_id,
                                    chosen_skill,
                                    int(new_vec.shape[0]),
                                    new_vec.astype(np.float32).tobytes(),
                                    float(new_cnt),
                                    cur_now,
                                ),
                            )
                    except ImportError:
                        pass

                # 4. Shadow evaluation log comparing baseline shortlist rank vs BT-reordered rank
                ordered = list(shortlist_order) if shortlist_order else [chosen_skill, *skipped_clean]
                baseline_rank = (ordered.index(chosen_skill) + 1) if chosen_skill in ordered else len(ordered) + 1
                reranked = sorted(
                    ordered,
                    key=lambda nm: (-bt_before.get(nm, 0.0), ordered.index(nm)),
                )
                online_rank = (reranked.index(chosen_skill) + 1) if chosen_skill in reranked else len(reranked) + 1
                mrr_delta = round((1.0 / max(1, online_rank)) - (1.0 / max(1, baseline_rank)), 4)
                conn.execute(
                    """
                    INSERT INTO online_eval_log (ts, conversation_id, chosen_skill, baseline_rank, online_rank, mrr_delta)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (cur_now, conv_id, chosen_skill, baseline_rank, online_rank, mrr_delta),
                )
            conn.close()
        except Exception as exc:
            logger.debug(f"Online learning update skipped: {exc}")

    def _refresh_cache(self) -> None:
        if not self.db_path.is_file():
            return
        try:
            st = self.db_path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return
        with self._lock:
            if self._cache_sig == sig:
                return
            triplets: List[Tuple[float, str, str, List[str]]] = []
            bt_map: Dict[str, float] = {}
            centroids: Dict[str, Any] = {}
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=1.0)
                tbls = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "online_preferences" in tbls:
                    for ts_val, r_prompt, chosen, skipped_json in conn.execute(
                        "SELECT ts, prompt, chosen_skill, skipped_skills FROM online_preferences ORDER BY id DESC LIMIT 200"
                    ).fetchall():
                        try:
                            skipped = json.loads(skipped_json) if skipped_json else []
                        except Exception:
                            skipped = []
                        if r_prompt and chosen:
                            triplets.append((float(ts_val), str(r_prompt), str(chosen), [str(s) for s in skipped if s]))
                if "online_bt_strengths" in tbls:
                    for sname, strength, updated_at in conn.execute(
                        "SELECT skill_name, strength, updated_at FROM online_bt_strengths"
                    ).fetchall():
                        dec = exp_time_decay(float(updated_at))
                        bt_map[str(sname)] = float(strength) * dec
                if "online_skill_centroids" in tbls:
                    try:
                        import numpy as np  # type: ignore
                        for sname, dim, blob, updated_at in conn.execute(
                            "SELECT skill_name, dim, vec, updated_at FROM online_skill_centroids WHERE model_id = ?",
                            (self.model_id,),
                        ).fetchall():
                            if blob:
                                dec = exp_time_decay(float(updated_at))
                                cvec = np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy()
                                centroids[str(sname)] = (cvec, dec)
                    except ImportError:
                        pass
                conn.close()
            except Exception:
                pass
            self._triplets = triplets
            self._bt_strengths = bt_map
            self._centroids = centroids
            self._cache_sig = sig

    def compute_biases(
        self,
        prompt: str,
        query_vec: Any,
        encode_fn: Callable[[str], Any],
        candidate_names: Optional[Sequence[str]] = None,
        min_sim: float = 0.65,
    ) -> Dict[str, float]:
        """Return bounded tie-breaking biases in `[-0.6, +1.8]` combining decayed triplets, BT & centroids."""
        if not prompt or query_vec is None or not self.db_path.is_file():
            return {}
        self._refresh_cache()

        try:
            import numpy as np  # type: ignore
        except ImportError:
            return {}

        allowed = set(candidate_names) if candidate_names is not None else None
        raw_biases: Dict[str, float] = {}
        now = time.time()

        # 1. Exponentially time-decayed triplet prompt cosine alignment
        for ts_val, r_prompt, chosen, skipped in self._triplets:
            if allowed is not None and chosen not in allowed and not any(s in allowed for s in skipped):
                continue
            r_vec = encode_fn(r_prompt)
            if r_vec is None:
                continue
            sim = float(np.dot(query_vec, r_vec))
            if sim < min_sim:
                continue
            dec = exp_time_decay(ts_val, now=now)
            if allowed is None or chosen in allowed:
                raw_biases[chosen] = min(1.8, raw_biases.get(chosen, 0.0) + (0.85 * sim * dec))
            for sk in skipped:
                if allowed is None or sk in allowed:
                    raw_biases[sk] = max(-0.6, raw_biases.get(sk, 0.0) - (0.25 * sim * dec))

        # 2. Residual skill preference centroids & global bounded Bradley-Terry prior
        target_names = allowed if allowed is not None else (set(self._bt_strengths) | set(self._centroids))
        for nm in target_names:
            bt_val = self._bt_strengths.get(nm, 0.0)
            if abs(bt_val) > 0.01:
                bt_nudge = max(-0.35, min(0.45, bt_val * 0.30))
                raw_biases[nm] = raw_biases.get(nm, 0.0) + bt_nudge
            if nm in self._centroids:
                c_vec, dec = self._centroids[nm]
                csim = float(np.dot(query_vec, c_vec))
                if csim > 0.50:
                    raw_biases[nm] = raw_biases.get(nm, 0.0) + (0.35 * (csim - 0.50) * dec)

        out: Dict[str, float] = {}
        for k, v in raw_biases.items():
            clamped = max(-0.6, min(1.8, float(v)))
            if abs(clamped) >= 0.05:
                out[k] = round(clamped, 3)
        return out
