"""Local CPU Semantic Brain v2: Multi-Vector Contrastive Distiller, Auto-Clusters, Hybrid RRF & Stage-2 Reranking.

All heavy dependencies (`numpy`, `onnxruntime`, `tokenizers`) load lazily and fail open
cleanly to pure-BM25F routing if absent or when local ONNX models are not cached on disk.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

from taxonomy.distiller import (
    DISTILL_VERSION,
    DistilledSkill,
    SkillFacet,
    compute_semantic_clusters,
    distill_catalog,
    distill_skill_facets,
)
from taxonomy.indexer import get_taxonomy_home
from taxonomy.models import SkillMetadata

logger = logging.getLogger("taxonomy.semantic_brain")

DEFAULT_EMBED_MODEL_ID = "Qdrant/bge-small-en-v1.5-onnx-Q"
DEFAULT_RERANK_MODEL_ID = "jinaai/jina-reranker-v1-turbo-en"
DEFAULT_RERANK_FALLBACK_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2"

MAX_BRAIN_CATALOG_SKILLS = 2500
MAX_SYNC_UNCACHED_EMBED = 250

_MAX_EMBED_TEXT_CHARS = 900
_MAX_RERANK_DOC_CHARS = 210
_DEFAULT_EMBED_MAX_LEN = 192
_DEFAULT_RERANK_MAX_LEN = 80

_NEG_PENALTY_LAMBDA = 0.50
_NEG_PENALTY_FLOOR = 0.64
_FACET_KIND_WEIGHTS: Dict[str, float] = {
    "identity": 1.00,
    "triggers": 0.98,
    "capability": 0.98,
    "section": 0.90,
}

# Lightweight standalone seed clusters used ONLY when `deduplicate_siblings()` is invoked without
# an active Semantic Brain auto-clustered catalog (e.g. isolated unit tests).
_STANDALONE_FALLBACK_CLUSTERS: Dict[str, str] = {
    "tdd": "tdd",
    "pstack-tdd": "tdd",
    "test-driven-development": "tdd",
    "gstack-qa": "qa_browser",
    "gstack-qa-only": "qa_browser",
    "gstack-browse": "qa_browser",
    "webapp-testing": "qa_browser",
    "pstack-unslop": "prose_cleanup",
    "no-prose": "prose_cleanup",
    "unslop": "ui_cleanup",
}

# Thread-safe process-wide caches for ONNX sessions & clean summary text
_SESSION_LOCK = threading.Lock()
_EMBEDDER_SESSIONS: Dict[str, "_OnnxBiEncoder"] = {}
_RERANKER_SESSIONS: Dict[str, "_OnnxCrossEncoder"] = {}
_DISTILLED_SUMMARY_CACHE: Dict[Tuple[str, float, str], str] = {}


@runtime_checkable
class SlmEscalationBackend(Protocol):
    """Optional pluggable Stage-3 local SLM tie-breaker for ultra-ambiguous ties."""

    def break_tie(
        self,
        prompt: str,
        candidates: Sequence[Tuple[str, str]],
    ) -> Optional[str]:
        """Return the winning skill name among candidates, or None to defer."""
        ...


def create_slm_escalation_backend() -> Optional[SlmEscalationBackend]:
    """Return Stage-3 SLM escalation backend only when explicitly configured via TAXONOMY_SLM_BACKEND."""
    mode = os.getenv("TAXONOMY_SLM_BACKEND", "off").strip().lower()
    if not mode or mode in {"off", "0", "false", "disabled", "none"}:
        return None
    # Pluggable hook point: callers or future extensions can set TAXONOMY_SLM_BACKEND=module:factory
    if ":" in mode:
        mod_name, attr_name = mode.split(":", 1)
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            factory = getattr(mod, attr_name)
            inst = factory()
            if isinstance(inst, SlmEscalationBackend):
                return inst
        except Exception as exc:
            logger.debug(f"Stage-3 SLM backend unavailable ({mode}): {exc}")
    return None


def get_sibling_cluster(
    skill_name: str,
    cluster_map: Optional[Dict[str, str]] = None,
) -> str:
    """Return canonical capability cluster ID from live auto-clusters, falling back cleanly."""
    clean = skill_name.lower().strip()
    if cluster_map:
        if skill_name in cluster_map:
            return cluster_map[skill_name]
        if clean in cluster_map:
            return cluster_map[clean]
    base = clean.split(":", 1)[1] if ":" in clean else clean
    if cluster_map and base in cluster_map:
        return cluster_map[base]
    return _STANDALONE_FALLBACK_CLUSTERS.get(base, base)


def deduplicate_siblings(
    ordered_names: Sequence[str],
    limit: int,
    max_per_cluster: int = 1,
    cluster_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Select up to `limit` skills prioritizing distinct semantic clusters before adding extras."""
    if limit <= 0:
        return []
    picked: List[str] = []
    deferred: List[str] = []
    cluster_counts: Dict[str, int] = {}

    for name in ordered_names:
        cluster = get_sibling_cluster(name, cluster_map=cluster_map)
        count = cluster_counts.get(cluster, 0)
        if count < max_per_cluster:
            picked.append(name)
            cluster_counts[cluster] = count + 1
            if len(picked) >= limit:
                return picked
        else:
            deferred.append(name)

    for name in deferred:
        if len(picked) >= limit:
            break
        if name not in picked:
            picked.append(name)
    return picked


def _candidate_model_cache_roots() -> List[Path]:
    roots: List[Path] = []
    env_dir = os.getenv("TAXONOMY_MODELS_DIR")
    if env_dir and env_dir.strip():
        roots.append(Path(env_dir.strip()).expanduser())
    roots.append(get_taxonomy_home() / "models")
    roots.append(Path(tempfile.gettempdir()) / "fastembed_cache")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _resolve_onnx_model_file(model_dir: Path) -> Optional[Path]:
    for rel in (
        "onnx/model_int8.onnx",
        "onnx/model_quantized.onnx",
        "model_optimized.onnx",
        "onnx/model.onnx",
        "model.onnx",
    ):
        candidate = model_dir / rel
        if candidate.is_file():
            return candidate
    return None


def _find_local_model_dir(model_id: str) -> Optional[Path]:
    """Locate a pre-downloaded ONNX model + tokenizer.json directory locally (never downloads)."""
    hf_folder = f"models--{model_id.replace('/', '--')}"
    short_name = model_id.split("/")[-1]

    def _valid_dir(d: Path) -> Optional[Path]:
        if not d.is_dir() or not (d / "tokenizer.json").is_file():
            return None
        return d if _resolve_onnx_model_file(d) is not None else None

    for root in _candidate_model_cache_roots():
        if not root.is_dir():
            continue
        direct = _valid_dir(root / short_name)
        if direct is not None:
            return direct
        hf_dir = root / hf_folder / "snapshots"
        if hf_dir.is_dir():
            try:
                for snap in sorted(hf_dir.iterdir(), reverse=True):
                    valid = _valid_dir(snap)
                    if valid is not None:
                        return valid
            except OSError:
                continue
    return None


def build_distilled_skill_profile(skill: SkillMetadata) -> str:
    """Build clean distilled single-string profile using universal automated facet distillation."""
    cache_key = (skill.name, float(getattr(skill, "mtime", 0.0)), str(skill.path or ""))
    cached = _DISTILLED_SUMMARY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    distilled = distill_skill_facets(skill)
    _DISTILLED_SUMMARY_CACHE[cache_key] = distilled.clean_summary
    return distilled.clean_summary


def profile_digest(text: str) -> str:
    raw = f"{DISTILL_VERSION}:{text}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


class _OnnxBiEncoder:
    """Direct onnxruntime + tokenizers bi-encoder wrapper with low CPU latency (<10 ms/query)."""

    def __init__(self, model_dir: Path, model_id: str = DEFAULT_EMBED_MODEL_ID):
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        model_file = _resolve_onnx_model_file(model_dir)
        tok_file = model_dir / "tokenizer.json"
        if model_file is None or not tok_file.is_file():
            raise FileNotFoundError(f"Missing ONNX or tokenizer.json in {model_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, max(2, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass

        self._np = np
        self.model_id = model_id
        self.pool_mode = "mean" if "nomic" in model_id.lower() else "cls"
        self.query_prefix = (
            "search_query: "
            if "nomic" in model_id.lower()
            else ("Represent this sentence for searching relevant passages: " if "arctic" in model_id.lower() else "")
        )
        self.doc_prefix = "search_document: " if "nomic" in model_id.lower() else ""

        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_DEFAULT_EMBED_MAX_LEN)

    def _pool_and_normalize(self, out: Any, mask: Any) -> Any:
        np = self._np
        if out.ndim == 3:
            if self.pool_mode == "mean":
                m_f = mask.astype(np.float32)[..., None]
                vecs = (out.astype(np.float32) * m_f).sum(axis=1) / np.maximum(m_f.sum(axis=1), 1e-9)
            else:
                vecs = out[:, 0, :].astype(np.float32)
        else:
            vecs = out.astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def encode_single(self, text: str, is_query: bool = True) -> Any:
        np = self._np
        prefixed = f"{self.query_prefix if is_query else self.doc_prefix}{text}"
        enc = self.tokenizer.encode(prefixed)
        ids = np.array([enc.ids], dtype=np.int64)
        mask = np.array([enc.attention_mask], dtype=np.int64)
        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        out = self.session.run(None, feeds)[0]
        return self._pool_and_normalize(out, mask)[0]

    def encode_batch(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        is_query: bool = False,
    ) -> List[Any]:
        if not texts:
            return []
        np = self._np
        prefix = self.query_prefix if is_query else self.doc_prefix
        vecs: List[Any] = []
        for start in range(0, len(texts), batch_size):
            chunk = [f"{prefix}{t}" for t in texts[start:start + batch_size]] if prefix else list(texts[start:start + batch_size])
            encs = self.tokenizer.encode_batch(chunk)
            max_len = min(_DEFAULT_EMBED_MAX_LEN, max(len(e.ids) for e in encs))
            n = len(encs)
            ids = np.zeros((n, max_len), dtype=np.int64)
            mask = np.zeros((n, max_len), dtype=np.int64)
            type_ids = np.zeros((n, max_len), dtype=np.int64)
            for row, enc in enumerate(encs):
                ln = min(max_len, len(enc.ids))
                ids[row, :ln] = enc.ids[:ln]
                mask[row, :ln] = enc.attention_mask[:ln]
                type_ids[row, :ln] = enc.type_ids[:ln]
            feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = type_ids
            out = self.session.run(None, feeds)[0]
            normed = self._pool_and_normalize(out, mask)
            for row in range(n):
                vecs.append(normed[row])
        return vecs


class _OnnxCrossEncoder:
    """Direct onnxruntime + tokenizers Stage-2 pairwise cross-encoder reranker (~60 ms/top-8)."""

    def __init__(self, model_dir: Path, model_id: str = DEFAULT_RERANK_MODEL_ID):
        import numpy as np  # type: ignore
        import onnxruntime as ort  # type: ignore
        from tokenizers import Tokenizer  # type: ignore

        model_file = _resolve_onnx_model_file(model_dir)
        tok_file = model_dir / "tokenizer.json"
        if model_file is None or not tok_file.is_file():
            raise FileNotFoundError(f"Missing ONNX or tokenizer.json in {model_dir}")

        self.model_id = model_id
        self._ent_idx: Optional[int] = None
        self._con_idx: Optional[int] = None
        cfg_file = model_dir / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                id2label = {int(k): str(v).lower() for k, v in (cfg.get("id2label") or {}).items()}
                ent_cand = next((k for k, v in id2label.items() if "entail" in v), None)
                con_cand = next((k for k, v in id2label.items() if "contradict" in v), None)
                if ent_cand is not None and con_cand is not None:
                    self._ent_idx = ent_cand
                    self._con_idx = con_cand
            except Exception:
                pass

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = min(8, max(2, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass

        self._np = np
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(tok_file))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_DEFAULT_RERANK_MAX_LEN)

    def score_query_doc_pairs(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        """Score arbitrary `(query_or_clause, doc_facet)` pairs in one batched ONNX call."""
        if not pairs:
            return []
        np = self._np
        trimmed = [(q[:400], d[:_MAX_RERANK_DOC_CHARS]) for q, d in pairs]
        encs = self.tokenizer.encode_batch(trimmed)
        max_len = min(_DEFAULT_RERANK_MAX_LEN, max(len(e.ids) for e in encs))
        n = len(encs)
        ids = np.zeros((n, max_len), dtype=np.int64)
        mask = np.zeros((n, max_len), dtype=np.int64)
        type_ids = np.zeros((n, max_len), dtype=np.int64)
        for row, enc in enumerate(encs):
            ln = min(max_len, len(enc.ids))
            ids[row, :ln] = enc.ids[:ln]
            mask[row, :ln] = enc.attention_mask[:ln]
            type_ids[row, :ln] = enc.type_ids[:ln]

        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = type_ids
        out = self.session.run(None, feeds)[0]
        if (
            out.ndim == 2
            and self._ent_idx is not None
            and self._con_idx is not None
            and out.shape[1] > max(self._ent_idx, self._con_idx)
        ):
            logits = out[:, self._ent_idx] - out[:, self._con_idx]
        elif out.ndim == 2:
            logits = out[:, 0]
        else:
            logits = out.reshape(-1)
        return [float(x) for x in logits]

    def score_pairs(self, query: str, docs: Sequence[str]) -> List[float]:
        return self.score_query_doc_pairs([(query, d) for d in docs])


def _env_session_cache_key(model_id: str) -> str:
    return "|".join((
        model_id,
        os.getenv("TAXONOMY_MODELS_DIR", ""),
        os.getenv("HF_HOME", ""),
        os.getenv("FASTEMBED_CACHE_PATH", ""),
        os.getenv("XDG_CACHE_HOME", ""),
        os.getenv("HOME", ""),
        os.getenv("USERPROFILE", ""),
        os.getenv("LOCALAPPDATA", ""),
        os.getenv("TAXONOMY_HOME", ""),
    ))


def _get_cached_embedder(model_id: str) -> Optional[_OnnxBiEncoder]:
    env_key = _env_session_cache_key(model_id)
    with _SESSION_LOCK:
        fast_cached = _EMBEDDER_SESSIONS.get(env_key)
        if fast_cached is not None:
            return fast_cached
    model_dir = _find_local_model_dir(model_id)
    if model_dir is None:
        return None
    key = f"{model_id}:{model_dir}"
    with _SESSION_LOCK:
        cached = _EMBEDDER_SESSIONS.get(key)
        if cached is not None:
            _EMBEDDER_SESSIONS[env_key] = cached
            return cached
        try:
            inst = _OnnxBiEncoder(model_dir, model_id=model_id)
            _EMBEDDER_SESSIONS[key] = inst
            _EMBEDDER_SESSIONS[env_key] = inst
            return inst
        except Exception as exc:
            logger.debug(f"Bi-encoder unavailable ({model_id}): {exc}")
            return None


def _get_cached_reranker(model_id: str) -> Optional[_OnnxCrossEncoder]:
    env_key = _env_session_cache_key(model_id)
    with _SESSION_LOCK:
        fast_cached = _RERANKER_SESSIONS.get(env_key)
        if fast_cached is not None:
            return fast_cached
    candidates = [model_id]
    if model_id == DEFAULT_RERANK_MODEL_ID:
        candidates.append(DEFAULT_RERANK_FALLBACK_MODEL_ID)

    for cand_id in candidates:
        model_dir = _find_local_model_dir(cand_id)
        if model_dir is None:
            continue
        key = f"{cand_id}:{model_dir}"
        with _SESSION_LOCK:
            cached = _RERANKER_SESSIONS.get(key)
            if cached is not None:
                _RERANKER_SESSIONS[env_key] = cached
                return cached
            try:
                inst = _OnnxCrossEncoder(model_dir, model_id=cand_id)
                _RERANKER_SESSIONS[key] = inst
                _RERANKER_SESSIONS[env_key] = inst
                return inst
            except Exception as exc:
                logger.debug(f"Cross-encoder unavailable ({cand_id}): {exc}")
    return None


@dataclass
class MultiClauseRetrievalResult:
    """Rich Stage-1 retrieval summary combining full-prompt, contrastive margin & clause winners."""

    dense_sims: Dict[str, float] = field(default_factory=dict)
    contrastive_margins: Dict[str, float] = field(default_factory=dict)
    rrf_scores: Dict[str, float] = field(default_factory=dict)
    best_facet_texts: Dict[str, str] = field(default_factory=dict)
    focus_queries: Dict[str, str] = field(default_factory=dict)
    clause_winners: List[Tuple[str, str, float]] = field(default_factory=list)  # (clause_text, skill_name, contrastive_score)
    cluster_map: Dict[str, str] = field(default_factory=dict)
    rerank_pool: List[str] = field(default_factory=list)


class LocalSemanticBrain:
    """Local CPU semantic brain with multi-vector contrastive SQLite v4 store, auto-clusters & Stage-2 reranking."""

    supports_hybrid: bool = True

    def __init__(
        self,
        embed_model_id: Optional[str] = None,
        rerank_model_id: Optional[str] = None,
        db_path: Optional[Path] = None,
        enable_reranker: bool = True,
    ):
        self.embed_model_id = embed_model_id or os.getenv("TAXONOMY_EMBED_MODEL", DEFAULT_EMBED_MODEL_ID)
        self.rerank_model_id = rerank_model_id or os.getenv("TAXONOMY_RERANK_MODEL", DEFAULT_RERANK_MODEL_ID)
        self.enable_reranker = enable_reranker
        self.db_path = db_path or self._default_db_path()
        self._lock = threading.Lock()

        # In-memory multi-vector contrastive index & clusters
        self._mem_matrix_key: Optional[str] = None
        self._mem_skill_names: List[str] = []
        self._mem_name_to_idx: Dict[str, int] = {}
        self._pos_matrix: Any = None       # (M_pos, D) float32 L2-normalized
        self._pos_skill_idx: Any = None    # (M_pos,) int32
        self._pos_texts: List[str] = []
        self._pos_kinds: List[str] = []
        self._identity_texts: Dict[str, str] = {}
        self._neg_matrix: Any = None       # (M_neg, D) float32 L2-normalized
        self._neg_skill_idx: Any = None    # (M_neg,) int32
        self._skill_to_cluster: Dict[str, str] = {}
        self._cluster_ids: List[str] = []
        self._cluster_centroids: Any = None  # (C, D) float32
        self._cluster_to_skill_indices: Dict[str, List[int]] = {}
        self._total_facets_cached: int = 0

        self._unavailable_reason: Optional[str] = None
        self._query_vec_cache: Dict[str, Any] = {}
        self._rerank_cache: Dict[Tuple[Tuple[str, str], ...], Dict[str, float]] = {}
        self._slm_backend: Optional[SlmEscalationBackend] = None
        self._slm_checked: bool = False
        self._online_engine: Any = None

    @staticmethod
    def _default_db_path() -> Path:
        if os.getenv("PYTEST_CURRENT_TEST") and not os.getenv("TAXONOMY_HOME"):
            return Path(tempfile.gettempdir()) / "taxonomy_pytest_semantic_brain.sqlite"
        return get_taxonomy_home() / "cache" / "semantic_brain.sqlite"

    def _get_embedder(self) -> Optional[_OnnxBiEncoder]:
        if self._unavailable_reason == "no_embedder":
            return None
        emb = _get_cached_embedder(self.embed_model_id)
        if emb is None:
            self._unavailable_reason = "no_embedder"
        return emb

    def _get_reranker(self) -> Optional[_OnnxCrossEncoder]:
        if not self.enable_reranker:
            return None
        return _get_cached_reranker(self.rerank_model_id)

    def _get_online_engine(self) -> Any:
        if self._online_engine is None:
            from taxonomy.online_learning import OnlinePreferenceEngine
            self._online_engine = OnlinePreferenceEngine(db_path=self.db_path)
        return self._online_engine

    def get_cluster_map(self) -> Dict[str, str]:
        return dict(self._skill_to_cluster)

    def get_index_stats(self) -> Dict[str, Any]:
        return {
            "skills_indexed": len(self._mem_skill_names),
            "pos_facets": int(self._pos_matrix.shape[0]) if self._pos_matrix is not None else 0,
            "neg_facets": int(self._neg_matrix.shape[0]) if self._neg_matrix is not None else 0,
            "clusters": len(self._cluster_ids),
            "embed_model": self.embed_model_id,
            "rerank_model": self.rerank_model_id,
        }

    def _open_db(self) -> Optional[sqlite3.Connection]:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=2.0)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_facet_vectors (
                    model_id TEXT NOT NULL,
                    skill_name TEXT NOT NULL,
                    facet_idx INTEGER NOT NULL,
                    polarity TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    content_sig TEXT NOT NULL,
                    distill_hash TEXT NOT NULL,
                    facet_text TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vec BLOB NOT NULL,
                    PRIMARY KEY (model_id, skill_name, polarity, facet_idx)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skill_clusters (
                    model_id TEXT NOT NULL,
                    catalog_hash TEXT NOT NULL,
                    skill_name TEXT NOT NULL,
                    cluster_id TEXT NOT NULL,
                    PRIMARY KEY (model_id, catalog_hash, skill_name)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facet_model_skill ON skill_facet_vectors(model_id, skill_name)"
            )
            return conn
        except Exception as exc:
            logger.debug(f"Semantic brain SQLite open skipped: {exc}")
            return None

    def ensure_catalog_indexed(
        self,
        skills: Sequence[SkillMetadata],
        catalog_hash: Optional[str] = None,
        allow_large_cold_embed: bool = False,
        force: bool = False,
    ) -> bool:
        """Load cached multi-facet pos/neg matrices from SQLite v4 and embed only missing/modified skills."""
        active_skills = [sk for sk in skills if getattr(sk, "status", "active") != "deprecated"]
        if not active_skills:
            return False
        if len(active_skills) > MAX_BRAIN_CATALOG_SKILLS and not allow_large_cold_embed:
            return False

        ordered_names = [sk.name for sk in active_skills]
        sig_by_name = {
            sk.name: (
                f"{DISTILL_VERSION}:{sk.content_hash}"
                if sk.content_hash
                else f"{DISTILL_VERSION}:{float(getattr(sk, 'mtime', 0.0)):.2f}"
            )
            for sk in active_skills
        }
        cache_sig = catalog_hash or hashlib.sha256(
            "|".join(f"{n}:{sig_by_name[n]}" for n in ordered_names).encode("utf-8", errors="ignore")
        ).hexdigest()[:16]

        with self._lock:
            if (
                not force
                and self._mem_matrix_key == cache_sig
                and self._pos_matrix is not None
                and (
                    len(self._mem_skill_names) == len(active_skills)
                    or (
                        len(active_skills) <= len(self._mem_skill_names)
                        and all(n in self._mem_name_to_idx for n in ordered_names)
                    )
                )
            ):
                return True

            emb = self._get_embedder()
            if emb is None:
                return False

            import numpy as np  # type: ignore

            # 1. Read already-cached skill facets from SQLite without reading unchanged SKILL.md bodies
            cached_by_skill: Dict[str, List[Tuple[int, str, str, str, str, Any]]] = {}
            cached_clusters: Dict[str, str] = {}
            conn = self._open_db()
            if conn is not None and not force:
                try:
                    rows = conn.execute(
                        """
                        SELECT skill_name, facet_idx, polarity, kind, content_sig, facet_text, dim, vec
                        FROM skill_facet_vectors
                        WHERE model_id = ?
                        ORDER BY skill_name, polarity DESC, facet_idx ASC
                        """,
                        (self.embed_model_id,),
                    ).fetchall()
                    for sname, fidx, pol, kind, csig, ftext, dim, blob in rows:
                        if sname in sig_by_name and csig == sig_by_name[sname] and blob:
                            vec = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                            cached_by_skill.setdefault(sname, []).append(
                                (int(fidx), str(pol), str(kind), str(csig), str(ftext), vec)
                            )
                    cl_rows = conn.execute(
                        "SELECT skill_name, cluster_id FROM skill_clusters WHERE model_id = ? AND catalog_hash = ?",
                        (self.embed_model_id, cache_sig),
                    ).fetchall()
                    for sname, cid in cl_rows:
                        if sname in sig_by_name:
                            cached_clusters[str(sname)] = str(cid)
                except Exception as exc:
                    logger.debug(f"SQLite v4 cache read error: {exc}")

            missing_skills = [
                sk for sk in active_skills
                if sk.name not in cached_by_skill
                or not any(item[1] == "pos" for item in cached_by_skill[sk.name])
            ]

            if missing_skills and len(missing_skills) > MAX_SYNC_UNCACHED_EMBED and not allow_large_cold_embed:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                return False

            # 2. Distill + batch-embed only missing or changed skills
            if missing_skills:
                # Extract cross-catalog boilerplate across full active catalog only when distilling multiple files
                distilled_map = (
                    distill_catalog(active_skills)
                    if (force or len(missing_skills) >= 5)
                    else {sk.name: distill_skill_facets(sk) for sk in missing_skills}
                )

                texts_to_embed: List[str] = []
                meta_to_embed: List[Tuple[str, int, str, str, str, str, str]] = []
                for sk in missing_skills:
                    d_sk: DistilledSkill = distilled_map[sk.name]
                    csig = sig_by_name[sk.name]
                    for idx_p, pf in enumerate(d_sk.pos_facets):
                        texts_to_embed.append(pf.text)
                        meta_to_embed.append((sk.name, idx_p, "pos", pf.kind, csig, d_sk.distill_hash, pf.text))
                    for idx_n, nf in enumerate(d_sk.neg_facets):
                        texts_to_embed.append(nf.text)
                        meta_to_embed.append((sk.name, idx_n, "neg", nf.kind, csig, d_sk.distill_hash, nf.text))

                embedded_vecs = emb.encode_batch(texts_to_embed, batch_size=32, is_query=False)
                for sk in missing_skills:
                    cached_by_skill[sk.name] = []

                rows_for_db: List[Tuple[Any, ...]] = []
                for (sname, fidx, pol, kind, csig, dhash, ftext), vec in zip(meta_to_embed, embedded_vecs):
                    cached_by_skill[sname].append((fidx, pol, kind, csig, ftext, vec))
                    rows_for_db.append((
                        self.embed_model_id,
                        sname,
                        fidx,
                        pol,
                        kind,
                        csig,
                        dhash,
                        ftext,
                        int(vec.shape[0]),
                        vec.astype(np.float32).tobytes(),
                    ))

                if conn is not None and rows_for_db:
                    try:
                        with conn:
                            missing_names = [sk.name for sk in missing_skills]
                            placeholders = ",".join("?" for _ in missing_names)
                            conn.execute(
                                f"DELETE FROM skill_facet_vectors WHERE model_id = ? AND skill_name IN ({placeholders})",
                                [self.embed_model_id, *missing_names],
                            )
                            conn.executemany(
                                """
                                INSERT OR REPLACE INTO skill_facet_vectors
                                (model_id, skill_name, facet_idx, polarity, kind, content_sig, distill_hash, facet_text, dim, vec)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                rows_for_db,
                            )
                    except Exception as exc:
                        logger.debug(f"SQLite v4 facet write error: {exc}")

            # 3. Assemble contiguous float32 pos/neg facet matrices + identity matrix
            pos_vecs: List[Any] = []
            pos_skill_indices: List[int] = []
            pos_texts: List[str] = []
            pos_kinds: List[str] = []
            identity_texts: Dict[str, str] = {}
            neg_vecs: List[Any] = []
            neg_skill_indices: List[int] = []
            identity_vecs: List[Any] = []
            name_to_idx: Dict[str, int] = {}

            for s_idx, sk in enumerate(active_skills):
                name_to_idx[sk.name] = s_idx
                entries = cached_by_skill.get(sk.name, [])
                id_vec = None
                for _fidx, pol, kind, _csig, ftext, vec in entries:
                    if pol == "pos":
                        pos_vecs.append(vec)
                        pos_skill_indices.append(s_idx)
                        pos_texts.append(ftext)
                        pos_kinds.append(kind)
                        if id_vec is None or kind == "identity":
                            id_vec = vec
                            identity_texts[sk.name] = ftext
                    else:
                        neg_vecs.append(vec)
                        neg_skill_indices.append(s_idx)
                if id_vec is None:
                    if conn is not None:
                        conn.close()
                    return False
                identity_vecs.append(id_vec)

            if not pos_vecs:
                if conn is not None:
                    conn.close()
                return False

            # 4. Load or compute automatic semantic clusters + centroid matrix
            if len(cached_clusters) == len(active_skills) and not force and not missing_skills:
                skill_to_cluster = cached_clusters
                grouped: Dict[str, List[int]] = {}
                for idx_s, sname in enumerate(ordered_names):
                    cid = skill_to_cluster[sname]
                    grouped.setdefault(cid, []).append(idx_s)
                cluster_ids = sorted(grouped.keys())
                id_mat = np.stack(identity_vecs, axis=0).astype(np.float32)
                c_vecs: List[Any] = []
                for cid in cluster_ids:
                    cvec = id_mat[grouped[cid]].mean(axis=0)
                    cvec = cvec / max(float(np.linalg.norm(cvec)), 1e-12)
                    c_vecs.append(cvec.astype(np.float32))
                cluster_centroids = np.stack(c_vecs, axis=0).astype(np.float32)
            else:
                skill_to_cluster, cluster_ids, cluster_centroids = compute_semantic_clusters(
                    active_skills,
                    identity_vecs,
                )
                if conn is not None:
                    try:
                        with conn:
                            conn.execute(
                                "DELETE FROM skill_clusters WHERE model_id = ? AND catalog_hash = ?",
                                (self.embed_model_id, cache_sig),
                            )
                            conn.executemany(
                                "INSERT OR REPLACE INTO skill_clusters (model_id, catalog_hash, skill_name, cluster_id) VALUES (?, ?, ?, ?)",
                                [(self.embed_model_id, cache_sig, sname, cid) for sname, cid in skill_to_cluster.items()],
                            )
                    except Exception as exc:
                        logger.debug(f"SQLite v4 cluster write error: {exc}")

            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

            cluster_to_indices: Dict[str, List[int]] = {}
            for idx_s, sname in enumerate(ordered_names):
                cid = skill_to_cluster.get(sname, sname)
                cluster_to_indices.setdefault(cid, []).append(idx_s)

            self._mem_skill_names = ordered_names
            self._mem_name_to_idx = name_to_idx
            self._pos_matrix = np.stack(pos_vecs, axis=0).astype(np.float32)
            self._pos_skill_idx = np.asarray(pos_skill_indices, dtype=np.int32)
            self._pos_texts = pos_texts
            self._pos_kinds = pos_kinds
            self._identity_texts = identity_texts
            self._neg_matrix = (
                np.stack(neg_vecs, axis=0).astype(np.float32)
                if neg_vecs
                else np.zeros((0, self._pos_matrix.shape[1]), dtype=np.float32)
            )
            self._neg_skill_idx = np.asarray(neg_skill_indices, dtype=np.int32)
            self._skill_to_cluster = skill_to_cluster
            self._cluster_ids = cluster_ids
            self._cluster_centroids = cluster_centroids
            self._cluster_to_skill_indices = cluster_to_indices
            self._mem_matrix_key = cache_sig
            self._total_facets_cached = len(pos_vecs) + len(neg_vecs)
            return True

    def _encode_query(self, prompt: str) -> Any:
        key = prompt[:_MAX_EMBED_TEXT_CHARS]
        cached = self._query_vec_cache.get(key)
        if cached is not None:
            return cached
        emb = self._get_embedder()
        if emb is None:
            return None
        vec = emb.encode_single(key, is_query=True)
        if len(self._query_vec_cache) > 128:
            self._query_vec_cache.clear()
        self._query_vec_cache[key] = vec
        return vec

    def encode_queries_batch(self, queries: Sequence[str]) -> List[Any]:
        """Encode [full_prompt, *clauses] in ONE single batched ONNX call (caches query_0 too)."""
        if not queries:
            return []
        if len(queries) == 1:
            q0 = self._encode_query(queries[0])
            return [q0] if q0 is not None else []
        emb = self._get_embedder()
        if emb is None:
            return []
        trimmed = [q[:_MAX_EMBED_TEXT_CHARS] for q in queries]
        if all(t in self._query_vec_cache for t in trimmed):
            return [self._query_vec_cache[t] for t in trimmed]
        vecs = emb.encode_batch(trimmed, batch_size=len(trimmed), is_query=True)
        for t, v in zip(trimmed, vecs):
            if len(self._query_vec_cache) > 128:
                self._query_vec_cache.clear()
            self._query_vec_cache[t] = v
        return vecs

    def _vectorized_contrastive_scores(
        self,
        q_vec: Any,
        allowed_skill_mask: Any,
        bm25_nonzero_indices: Optional[Set[int]] = None,
    ) -> Tuple[Any, Any, Dict[int, str]]:
        """Compute per-skill `(max_pos_sim, contrastive_margin, best_pos_facet_text)` via numpy."""
        import numpy as np  # type: ignore

        n_skills = len(self._mem_skill_names)
        active_mask = allowed_skill_mask.copy()

        # 2-stage hierarchical auto-cluster neighborhood filter for large catalogs (N > 250)
        if n_skills > 250 and self._cluster_centroids is not None and len(self._cluster_ids) > 12:
            c_sims = self._cluster_centroids @ q_vec
            keep_k = min(len(self._cluster_ids), max(24, int(len(self._cluster_ids) * 0.40)))
            top_c_idx = np.argpartition(-c_sims, keep_k - 1)[:keep_k]
            hier_mask = np.zeros(n_skills, dtype=bool)
            for ci in top_c_idx.tolist():
                for s_idx in self._cluster_to_skill_indices.get(self._cluster_ids[ci], ()):
                    hier_mask[s_idx] = True
            if bm25_nonzero_indices:
                for s_idx in bm25_nonzero_indices:
                    hier_mask[s_idx] = True
            active_mask = active_mask & hier_mask

        pos_max = np.zeros(n_skills, dtype=np.float32)
        weighted_best = np.zeros(n_skills, dtype=np.float32)
        id_sim = np.zeros(n_skills, dtype=np.float32)
        best_facet_text: Dict[int, str] = {}
        if self._pos_matrix is not None and self._pos_matrix.shape[0] > 0:
            facet_mask = active_mask[self._pos_skill_idx]
            sel_rows = np.flatnonzero(facet_mask)
            if sel_rows.size > 0:
                dots = self._pos_matrix[sel_rows] @ q_vec
                s_indices = self._pos_skill_idx[sel_rows]
                pos_kinds = self._pos_kinds
                weights_map = _FACET_KIND_WEIGHTS
                best_row_for_skill: Dict[int, int] = {}
                for pos_i, s_i, dot_val in zip(sel_rows.tolist(), s_indices.tolist(), dots.tolist()):
                    kind_k = pos_kinds[pos_i] if pos_i < len(pos_kinds) else "section"
                    w_val = dot_val * weights_map.get(kind_k, 0.90)
                    if kind_k == "identity" and dot_val > float(id_sim[s_i]):
                        id_sim[s_i] = dot_val
                    if w_val > float(weighted_best[s_i]):
                        weighted_best[s_i] = w_val
                        best_row_for_skill[s_i] = pos_i
                for s_i, row_i in best_row_for_skill.items():
                    best_facet_text[s_i] = self._pos_texts[row_i]
                pos_max = np.where(
                    id_sim > 0.0,
                    0.60 * id_sim + 0.40 * weighted_best,
                    weighted_best,
                ).astype(np.float32)

        neg_max = np.zeros(n_skills, dtype=np.float32)
        if self._neg_matrix is not None and self._neg_matrix.shape[0] > 0:
            n_mask = active_mask[self._neg_skill_idx]
            sel_neg = np.flatnonzero(n_mask)
            if sel_neg.size > 0:
                ndots = self._neg_matrix[sel_neg] @ q_vec
                ns_indices = self._neg_skill_idx[sel_neg]
                for s_i, dot_val in zip(ns_indices.tolist(), ndots.tolist()):
                    if dot_val > float(neg_max[s_i]):
                        neg_max[s_i] = dot_val

        penalty = (
            _NEG_PENALTY_LAMBDA * np.maximum(0.0, neg_max - _NEG_PENALTY_FLOOR)
            + 0.35 * np.maximum(0.0, neg_max - pos_max)
        )
        contrastive = np.maximum(0.0, pos_max - penalty)
        contrastive[~active_mask] = 0.0
        pos_max[~active_mask] = 0.0
        return pos_max, contrastive, best_facet_text

    def score_texts(
        self,
        prompt: str,
        candidates: Dict[str, str],
        catalog_hash: Optional[str] = None,
    ) -> Dict[str, float]:
        """SemanticProvider-compatible cosine scoring for arbitrary prompt vs candidate text map."""
        if not prompt or not candidates:
            return {}
        emb = self._get_embedder()
        if emb is None:
            return {}
        import numpy as np  # type: ignore

        q_vec = self._encode_query(prompt)
        if q_vec is None:
            return {}

        if self._pos_matrix is not None and all(k in self._mem_name_to_idx for k in candidates):
            allowed = np.zeros(len(self._mem_skill_names), dtype=bool)
            for k in candidates:
                allowed[self._mem_name_to_idx[k]] = True
            pos_max, _cont, _bf = self._vectorized_contrastive_scores(q_vec, allowed)
            out: Dict[str, float] = {}
            for k in candidates:
                val = float(pos_max[self._mem_name_to_idx[k]])
                if val > 0.0:
                    out[k] = round(val, 4)
            return out

        keys = list(candidates.keys())
        texts = [candidates[k] for k in keys]
        doc_vecs = emb.encode_batch(texts, batch_size=32, is_query=False)
        out = {}
        for k, d_vec in zip(keys, doc_vecs):
            sim = float(np.dot(q_vec, d_vec))
            if sim > 0.0:
                out[k] = round(sim, 4)
        return out

    def hybrid_multi_clause_retrieve(
        self,
        prompt: str,
        clauses: Sequence[str],
        eligible_skills: Sequence[SkillMetadata],
        bm25_scores: Dict[str, float],
        catalog_hash: Optional[str] = None,
        dense_min_sim: float = 0.28,
        rrf_k: int = 40,
        max_rerank_pool: int = 12,
    ) -> MultiClauseRetrievalResult:
        """Stage-1 Multi-Vector Contrastive + Multi-Clause + BM25F RRF Retrieval."""
        res = MultiClauseRetrievalResult()
        if not prompt or not eligible_skills:
            return res
        if not self.ensure_catalog_indexed(eligible_skills, catalog_hash=catalog_hash):
            return res

        import numpy as np  # type: ignore

        query_list = [prompt]
        for cl in clauses:
            c_clean = cl.strip()
            if c_clean and c_clean.lower() != prompt.strip().lower():
                query_list.append(c_clean)
        query_vecs = self.encode_queries_batch(query_list[:5])
        if not query_vecs:
            return res

        n_skills = len(self._mem_skill_names)
        allowed = np.zeros(n_skills, dtype=bool)
        for sk in eligible_skills:
            idx = self._mem_name_to_idx.get(sk.name)
            if idx is not None:
                allowed[idx] = True

        bm25_nonzero_indices: Set[int] = set()
        for name, sc in bm25_scores.items():
            if sc > 0.0 and name in self._mem_name_to_idx:
                idx = self._mem_name_to_idx[name]
                if allowed[idx]:
                    bm25_nonzero_indices.add(idx)

        # Full prompt vectorized scoring (row 0)
        full_pos, full_cont, full_best_texts = self._vectorized_contrastive_scores(
            query_vecs[0], allowed, bm25_nonzero_indices=bm25_nonzero_indices
        )

        best_pos = full_pos.copy()
        best_cont = full_cont.copy()
        best_texts: Dict[int, str] = dict(full_best_texts)
        focus_query_by_idx: Dict[int, str] = {}

        # Sub-clause batched evaluation (rows 1..Q-1) for multi-intent retrieval
        clause_winners: List[Tuple[str, str, float]] = []
        used_winner_clusters: Set[str] = set()
        if len(query_vecs) > 1:
            for c_text, c_vec in zip(query_list[1:], query_vecs[1:]):
                c_pos, c_cont, c_facets = self._vectorized_contrastive_scores(
                    c_vec, allowed, bm25_nonzero_indices=bm25_nonzero_indices
                )
                top_indices = np.argsort(-c_cont)[:6].tolist()
                chosen_for_clause: Optional[Tuple[int, float]] = None
                for ci in top_indices:
                    score_ci = float(c_cont[ci])
                    if score_ci < 0.42:
                        break
                    cname = self._mem_skill_names[ci]
                    cl_id = get_sibling_cluster(cname, cluster_map=self._skill_to_cluster)
                    if cl_id not in used_winner_clusters or chosen_for_clause is None:
                        chosen_for_clause = (ci, score_ci)
                        if cl_id not in used_winner_clusters:
                            used_winner_clusters.add(cl_id)
                            break
                if chosen_for_clause is not None:
                    win_idx, win_score = chosen_for_clause
                    win_name = self._mem_skill_names[win_idx]
                    clause_winners.append((c_text, win_name, round(win_score, 4)))

                # Promote sub-clause similarity where it beats the diluted full-prompt vector
                better_mask = (c_cont > best_cont) & (c_cont >= 0.46)
                for b_idx in np.flatnonzero(better_mask).tolist():
                    best_cont[b_idx] = c_cont[b_idx]
                    best_pos[b_idx] = max(float(best_pos[b_idx]), float(c_pos[b_idx]))
                    if b_idx in c_facets:
                        best_texts[b_idx] = c_facets[b_idx]
                    focus_query_by_idx[b_idx] = c_text

        eligible_names = {s.name for s in eligible_skills}
        for sk in eligible_skills:
            idx = self._mem_name_to_idx.get(sk.name)
            if idx is None:
                continue
            psim = float(best_pos[idx])
            cmar = float(best_cont[idx])
            if psim > 0.0:
                res.dense_sims[sk.name] = round(psim, 4)
            if cmar > 0.0:
                res.contrastive_margins[sk.name] = round(cmar, 4)
            if idx in best_texts:
                res.best_facet_texts[sk.name] = best_texts[idx]
            res.focus_queries[sk.name] = focus_query_by_idx.get(idx, prompt)

        bm25_ranked = sorted(
            ((n, sc) for n, sc in bm25_scores.items() if n in eligible_names and sc > 0.0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        dense_ranked = sorted(
            ((n, cm) for n, cm in res.contrastive_margins.items() if cm >= dense_min_sim),
            key=lambda kv: (-kv[1], kv[0]),
        )

        bm25_rank_map = {n: r for r, (n, _) in enumerate(bm25_ranked, start=1)}
        dense_rank_map = {n: r for r, (n, _) in enumerate(dense_ranked, start=1)}

        rrf: Dict[str, float] = {}
        for name in set(bm25_rank_map) | set(dense_rank_map):
            s = 0.0
            if name in bm25_rank_map:
                s += 1.0 / (rrf_k + bm25_rank_map[name])
            if name in dense_rank_map:
                s += 1.30 / (rrf_k + dense_rank_map[name])
            rrf[name] = s

        res.rrf_scores = rrf
        res.clause_winners = clause_winners
        res.cluster_map = dict(self._skill_to_cluster)

        # Build capped top-8 Stage-2 pool guaranteeing distinct-cluster clause winners + top RRF/BM25/Dense
        pool: List[str] = []
        seen_pool: Set[str] = set()

        def _push(cand: str) -> None:
            if cand not in seen_pool and len(pool) < max_rerank_pool:
                seen_pool.add(cand)
                pool.append(cand)

        for _ctext, win_name, _wsc in clause_winners:
            _push(win_name)
        for n in sorted(rrf.keys(), key=lambda x: (-rrf[x], -bm25_scores.get(x, 0.0), x))[:6]:
            _push(n)
        for n, _ in bm25_ranked[:5]:
            _push(n)
        for n, _ in dense_ranked[:5]:
            _push(n)

        res.rerank_pool = pool
        return res

    def hybrid_rrf_scores(
        self,
        prompt: str,
        eligible_skills: Sequence[SkillMetadata],
        bm25_scores: Dict[str, float],
        catalog_hash: Optional[str] = None,
        dense_min_sim: float = 0.28,
        rrf_k: int = 40,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Backward-compatible Stage-1 hybrid wrapper delegating to multi-vector contrastive retrieval."""
        ret = self.hybrid_multi_clause_retrieve(
            prompt=prompt,
            clauses=(),
            eligible_skills=eligible_skills,
            bm25_scores=bm25_scores,
            catalog_hash=catalog_hash,
            dense_min_sim=dense_min_sim,
            rrf_k=rrf_k,
        )
        return ret.contrastive_margins, ret.rrf_scores

    def rerank(
        self,
        prompt: str,
        candidates: Sequence[SkillMetadata],
        top_k: int = 12,
        best_facets: Optional[Dict[str, str]] = None,
        focus_queries: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        """Stage-2 Cross-Encoder reranking against each skill's identity-anchored distilled facet."""
        if not prompt or not candidates or not self.enable_reranker:
            return {}
        subset = list(candidates[:top_k])
        pairs: List[Tuple[str, str]] = []
        cache_items: List[Tuple[str, str]] = []
        for sk in subset:
            q_for_sk = (focus_queries.get(sk.name) if focus_queries else None) or prompt
            id_txt = self._identity_texts.get(sk.name) or build_distilled_skill_profile(sk)
            bf = (best_facets.get(sk.name) if best_facets else None) or ""
            if bf and bf[:80].lower() != id_txt[:80].lower():
                doc_for_sk = f"{id_txt} | {bf}"[:_MAX_RERANK_DOC_CHARS]
            else:
                doc_for_sk = id_txt[:_MAX_RERANK_DOC_CHARS]
            pairs.append((q_for_sk, doc_for_sk))
            cache_items.append((sk.name, f"{q_for_sk[:120]}|{doc_for_sk[:80]}"))

        ckey = tuple(cache_items)
        cached = self._rerank_cache.get(ckey)
        if cached is not None:
            return dict(cached)

        reranker = self._get_reranker()
        if reranker is None:
            return {}
        try:
            logits = reranker.score_query_doc_pairs(pairs)
            out = {sk.name: round(float(logit), 4) for sk, logit in zip(subset, logits)}
            if len(self._rerank_cache) >= 64:
                self._rerank_cache.clear()
            self._rerank_cache[ckey] = dict(out)
            return out
        except Exception as exc:
            logger.debug(f"Cross-encoder rerank failed: {exc}")
            return {}

    def maybe_break_tie_with_slm(
        self,
        prompt: str,
        candidate_skills: Sequence[SkillMetadata],
    ) -> Optional[str]:
        if not self._slm_checked:
            self._slm_checked = True
            self._slm_backend = create_slm_escalation_backend()
        if self._slm_backend is None or not candidate_skills:
            return None
        try:
            cands = [(sk.name, build_distilled_skill_profile(sk)[:240]) for sk in candidate_skills[:5]]
            return self._slm_backend.break_tie(prompt, cands)
        except Exception:
            return None

    def compute_online_preference_biases(
        self,
        prompt: str,
        candidate_names: Optional[Sequence[str]] = None,
        min_sim: float = 0.65,
    ) -> Dict[str, float]:
        """Compute bounded online tie-breaking biases using OnlinePreferenceEngine (time decay + BT + centroids)."""
        if not prompt or not self.db_path.is_file():
            return {}
        emb = self._get_embedder()
        if emb is None:
            return {}
        q_vec = self._encode_query(prompt)
        if q_vec is None:
            return {}
        engine = self._get_online_engine()
        return engine.compute_biases(
            prompt=prompt,
            query_vec=q_vec,
            encode_fn=self._encode_query,
            candidate_names=candidate_names,
            min_sim=min_sim,
        )


_GLOBAL_BRAIN_LOCK = threading.Lock()
_GLOBAL_BRAIN: Optional[LocalSemanticBrain] = None


def create_local_semantic_brain(
    force: bool = False,
) -> Optional[LocalSemanticBrain]:
    """Return cached always-on LocalSemanticBrain v2 when local ONNX models + runtime exist, else None."""
    global _GLOBAL_BRAIN
    if not force:
        brain_flag = os.getenv("TAXONOMY_SEMANTIC_BRAIN", "").strip().lower()
        backend_flag = os.getenv("TAXONOMY_SEMANTIC_BACKEND", "").strip().lower()
        if brain_flag in {"off", "0", "false", "disabled", "none"}:
            return None
        if backend_flag in {"off", "0", "false", "disabled", "none"}:
            return None

    embed_id = os.getenv("TAXONOMY_EMBED_MODEL", DEFAULT_EMBED_MODEL_ID)
    with _GLOBAL_BRAIN_LOCK:
        if _GLOBAL_BRAIN is not None:
            return _GLOBAL_BRAIN
        try:
            import numpy  # noqa: F401
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return None
        if _find_local_model_dir(embed_id) is None:
            return None
        _GLOBAL_BRAIN = LocalSemanticBrain(embed_model_id=embed_id)
        return _GLOBAL_BRAIN
