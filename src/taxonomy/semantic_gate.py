"""Compound Lexical & Intent-Cluster Gate (ISS-11).

Provides zero-token, deterministic domain intent clustering for ambiguous engineering prompts,
with an optional pluggable SemanticProvider interface for external embedding/similarity models.
"""

from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Set, Tuple, runtime_checkable
import json
import math
import os
import urllib.error
import urllib.request

from taxonomy.models import GateResult
from taxonomy.resolver import STOP_WORDS, WORD_REGEX, normalize_stem
from taxonomy.security import validate_loopback_origin

# Recognized 2-letter technical tokens preserved during intent clustering
FALLBACK_2LETTER_TOKENS: FrozenSet[str] = frozenset({
    "ui", "ux", "db", "ci", "cd", "qa", "go", "ai", "js", "ts", "ip", "os", "io", "pr",
})

# Raw category intent profiles (lexical domain clustering)
CATEGORY_INTENT_PROFILES: Dict[str, FrozenSet[str]] = {
    "security.blockchain": frozenset({
        "siphon", "drain", "liquidity", "slippage", "exploit", "rugpull",
        "arbitrage", "collateral", "insolvent", "unbacked", "flashloan",
        "reentrancy", "frontrun", "mev", "mempool", "sybil", "oracle",
        "bytecode", "assembly", "selfdestruct", "delegatecall", "overflow",
    }),
    "ui.frontend": frozenset({
        "clunky", "jarring", "transition", "stutter", "misaligned", "viewport",
        "flicker", "overflow", "padding", "margin", "unresponsive", "squished",
        "overlap", "wrap", "truncat", "scrollable", "sticky", "typography",
        "contrast", "kerning", "palette", "elevation", "backdrop",
    }),
    "frontend.engineering": frozenset({
        "hydration", "hydrate", "rerender", "memoize", "repaint", "reflow",
        "suspense", "waterfall", "virtualize", "bundle", "treeshake",
        "debounce", "throttle", "dom", "vdom", "props", "propsdrilling",
    }),
    "backend.api": frozenset({
        "endpoint", "controller", "payload", "serializ", "deserializ", "middleware",
        "cors", "webhook", "grpc", "protobuf", "rest", "graphql", "rpc",
        "ratelimit", "idempotency", "circuitbreaker", "backpressure", "ingress",
    }),
    "db.primary": frozenset({
        "migration", "deadlock", "slowquery", "sharding", "replica", "replication",
        "transaction", "isolation", "indexes", "autovacuum", "vacuuming", "wal", "connectionpool",
        "pooling", "lockup", "cascade", "foreignkey", "unindexed",
    }),
    "ops.performance": frozenset({
        "bottleneck", "choke", "stall", "sluggish", "slowdown", "spike",
        "saturation", "exhaustion", "thrashing", "deadlock", "starvation",
        "timeout", "hung", "unresponsive", "overload", "profiling", "flamegraph",
    }),
    "devops.ci": frozenset({
        "containerize", "dockerfile", "pipeline", "artifact", "runner", "workflow",
        "manifest", "helm", "k8s", "kubernetes", "rollout", "canary", "ingress",
    }),
    "decision.review": frozenset({
        "dispute", "disagree", "weigh", "tradeoff", "verdict", "consensus",
        "adjudicate", "debate", "objection", "deliberat", "scrutiny", "critique",
        "unbiased", "dissent", "assessment",
    }),
    "verification.qa": frozenset({
        "regress", "flake", "flaky", "untested", "broken", "failing",
        "assert", "mock", "stub", "fixture", "coverage", "unverified",
        "snapshot", "fuzz", "fuzzer", "mutation", "smoke",
    }),
}

# Pre-normalized intent profiles containing both raw terms and their normalized stems
# so inflected/stemmed forms (e.g. "migration" -> "migr", "padding" -> "padd") always match.
STEMMED_CATEGORY_INTENT_PROFILES: Dict[str, FrozenSet[str]] = {
    cat: frozenset(
        set(terms) | {normalize_stem(t) for t in terms if len(t) >= 3}
    )
    for cat, terms in CATEGORY_INTENT_PROFILES.items()
}


@runtime_checkable
class SemanticProvider(Protocol):
    """Pluggable interface for optional external neural embeddings or semantic models."""

    def compute_similarity(self, prompt: str, target_categories: List[str]) -> Dict[str, float]:
        """Return similarity scores in [0.0, 1.0] for each target category."""
        ...


@runtime_checkable
class SkillSemanticProvider(Protocol):
    """Pluggable interface for optional skill-level semantic similarity scoring."""

    def score_texts(
        self,
        prompt: str,
        candidates: Dict[str, str],
        catalog_hash: Optional[str] = None,
    ) -> Dict[str, float]:
        """Return cosine similarity scores in [0.0, 1.0] per candidate key."""
        ...


_SUPPORTED_BACKENDS = frozenset({"fastembed", "sentence-transformers", "ollama", "auto"})


def _is_loopback_url(url: str) -> bool:
    """Validate that an endpoint URL targets HTTP(S) on loopback only."""
    return validate_loopback_origin(url, require_origin=True)


def _normalize_vec(raw_vec: Any) -> Optional[List[float]]:
    try:
        vec = [float(x) for x in raw_vec]
    except Exception:
        return None
    if not vec:
        return None
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return None
    return [v / norm for v in vec]


def _cosine_dot(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    sim = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(1.0, sim))


class LocalEmbeddingSemanticProvider:
    """Lazy, fail-open local embedding provider (fastembed, sentence-transformers, or loopback Ollama)."""

    def __init__(
        self,
        backend: str = "auto",
        model: Optional[str] = None,
        ollama_url: Optional[str] = None,
        timeout_s: float = 2.0,
    ):
        clean_backend = (backend or "auto").strip().lower()
        if clean_backend not in _SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported local semantic backend: {backend!r}")
        self.backend = clean_backend
        self.model = model.strip() if isinstance(model, str) and model.strip() else None
        self.ollama_url = (ollama_url or os.getenv("TAXONOMY_OLLAMA_URL") or "http://127.0.0.1:11434").strip()
        self.timeout_s = max(0.2, float(timeout_s))
        self._resolved_backend: Optional[str] = None
        self._backend_obj: Any = None
        self._backend_init_attempted: bool = False
        self._embed_cache: Dict[Tuple[str, str], Tuple[str, List[float]]] = {}

    def _init_fastembed(self) -> Optional[Any]:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
            return TextEmbedding(model_name=self.model or "BAAI/bge-small-en-v1.5")
        except Exception:
            return None

    def _init_sentence_transformers(self) -> Optional[Any]:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            return SentenceTransformer(self.model or "all-MiniLM-L6-v2")
        except Exception:
            return None

    def _init_backend_by_name(self, name: str) -> Optional[Any]:
        if name == "fastembed":
            return self._init_fastembed()
        if name == "sentence-transformers":
            return self._init_sentence_transformers()
        if name == "ollama" and _is_loopback_url(self.ollama_url):
            return "ollama"
        return None

    def _ensure_backend(self) -> Optional[str]:
        if self._backend_init_attempted:
            return self._resolved_backend
        self._backend_init_attempted = True

        candidates = (
            ("fastembed", "sentence-transformers", "ollama")
            if self.backend == "auto"
            else (self.backend,)
        )
        for cand in candidates:
            if self.backend == "auto" and cand == "ollama" and not os.getenv("TAXONOMY_OLLAMA_URL"):
                continue
            obj = self._init_backend_by_name(cand)
            if obj is not None:
                self._backend_obj = obj
                self._resolved_backend = cand
                break

        return self._resolved_backend

    def _post_ollama_json(self, path: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not _is_loopback_url(self.ollama_url):
            return None
        endpoint = self.ollama_url.rstrip("/") + path
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _embed_via_ollama_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        model_name = self.model or "nomic-embed-text"
        batch_data = self._post_ollama_json("/api/embed", {"model": model_name, "input": texts})
        if batch_data and isinstance(batch_data.get("embeddings"), list):
            raw_list = batch_data["embeddings"]
            if len(raw_list) == len(texts):
                return [_normalize_vec(v) for v in raw_list]

        results: List[Optional[List[float]]] = []
        consecutive_failures = 0
        for idx, text in enumerate(texts):
            if consecutive_failures >= 2:
                results.extend([None] * (len(texts) - idx))
                break
            single = self._post_ollama_json("/api/embeddings", {"model": model_name, "prompt": text})
            vec = _normalize_vec(single["embedding"]) if (single and isinstance(single.get("embedding"), list)) else None
            if vec is None:
                consecutive_failures += 1
            else:
                consecutive_failures = 0
            results.append(vec)
        return results

    def _embed_texts(self, texts: List[str]) -> List[Optional[List[float]]]:
        backend = self._ensure_backend()
        if not backend or not texts:
            return [None for _ in texts]
        embedders = {
            "fastembed": lambda items: [_normalize_vec(v) for v in list(self._backend_obj.embed(items))],
            "sentence-transformers": lambda items: [_normalize_vec(v) for v in self._backend_obj.encode(items, normalize_embeddings=True)],
            "ollama": self._embed_via_ollama_batch,
        }
        try:
            fn = embedders.get(backend)
            if fn is not None:
                return fn(texts)
        except Exception:
            return [None for _ in texts]
        return [None for _ in texts]

    def score_texts(
        self,
        prompt: str,
        candidates: Dict[str, str],
        catalog_hash: Optional[str] = None,
    ) -> Dict[str, float]:
        """Score candidate texts by cosine similarity against cached L2-normalized embeddings."""
        if not prompt or not candidates or not self._ensure_backend():
            return {}

        prompt_vecs = self._embed_texts([prompt])
        if not prompt_vecs or prompt_vecs[0] is None:
            return {}
        prompt_vec = prompt_vecs[0]

        ns = catalog_hash or "__default__"
        missing_keys: List[str] = []
        missing_texts: List[str] = []
        for key, text in candidates.items():
            cached = self._embed_cache.get((ns, key))
            if cached is None or cached[0] != text:
                missing_keys.append(key)
                missing_texts.append(text)

        if missing_texts:
            embedded = self._embed_texts(missing_texts)
            for key, text, vec in zip(missing_keys, missing_texts, embedded):
                if vec is not None:
                    self._embed_cache[(ns, key)] = (text, vec)

        scores: Dict[str, float] = {}
        for key in candidates:
            cached = self._embed_cache.get((ns, key))
            if cached is not None:
                sim = _cosine_dot(prompt_vec, cached[1])
                if sim > 0.0:
                    scores[key] = round(sim, 4)
        return scores


def create_local_semantic_provider(
    backend: Optional[str] = None,
    model: Optional[str] = None,
    ollama_url: Optional[str] = None,
) -> Optional[LocalEmbeddingSemanticProvider]:
    """Return a lazy LocalEmbeddingSemanticProvider only when configured, else None."""
    selected = os.getenv("TAXONOMY_SEMANTIC_BACKEND", "") if backend is None else backend
    clean = (selected or "").strip().lower()
    if not clean or clean in ("none", "off", "false", "0", "disabled"):
        return None
    if clean not in _SUPPORTED_BACKENDS:
        return None
    selected_model = model if model is not None else os.getenv("TAXONOMY_SEMANTIC_MODEL")
    return LocalEmbeddingSemanticProvider(backend=clean, model=selected_model, ollama_url=ollama_url)


class IntentClusterFallbackGate:
    """Zero-token lexical intent clustering engine for ambiguous engineering prompts.
    
    Catches subtle technical intent through domain-specific lexical clusters without
    external LLM token consumption, while supporting an optional SemanticProvider.
    """

    def __init__(
        self,
        min_intent_hits: int = 1,
        semantic_provider: Optional[SemanticProvider] = None,
        provider_similarity_threshold: float = 0.65,
    ):
        self.min_intent_hits = min_intent_hits
        self.semantic_provider = semantic_provider
        self.provider_similarity_threshold = provider_similarity_threshold

    def evaluate_fallback(self, prompt: str, base_result: GateResult) -> GateResult:
        """Promote an unmatched prompt to routed if it exhibits strong domain intent tokens or semantic similarity."""
        # If gate already routed, zero work needed
        if base_result.should_route:
            return base_result

        # 1. Optional pluggable neural/embedding semantic provider evaluation
        if self.semantic_provider is not None:
            try:
                categories = list(CATEGORY_INTENT_PROFILES.keys())
                sim_scores = self.semantic_provider.compute_similarity(prompt, categories)
                if sim_scores:
                    best_cat, best_score = max(sim_scores.items(), key=lambda item: item[1])
                    if best_score >= self.provider_similarity_threshold:
                        return GateResult(
                            should_route=True,
                            tier=2,
                            reason=f"semantic_provider_fallback ({best_cat}, score: {best_score:.2f}) [semantic_fallback: {best_cat}]",
                            latency_ms=base_result.latency_ms,
                        )
            except Exception:
                # Pluggable provider fails open to deterministic lexical clustering
                pass

        # 2. Fast zero-token lexical intent-cluster matching (matching both raw tokens and normalized stems)
        tokens = WORD_REGEX.findall(prompt.lower())
        prompt_features: Set[str] = set()
        for w in tokens:
            if w in STOP_WORDS:
                continue
            if len(w) >= 3:
                prompt_features.add(w)
                prompt_features.add(normalize_stem(w))
            elif w in FALLBACK_2LETTER_TOKENS:
                prompt_features.add(w)

        best_category: Optional[str] = None
        max_hits = 0

        for category, intent_terms in STEMMED_CATEGORY_INTENT_PROFILES.items():
            hits = len(prompt_features.intersection(intent_terms))
            if hits > max_hits:
                max_hits = hits
                best_category = category

        if max_hits >= self.min_intent_hits and best_category:
            return GateResult(
                should_route=True,
                tier=2,
                reason=f"intent_cluster_fallback (semantic_fallback: {best_category}, hits: {max_hits})",
                latency_ms=base_result.latency_ms,
            )

        return base_result


# Backward compatibility alias (ISS-11: accurately reframed from "semantic" to intent-cluster)
SemanticFallbackGate = IntentClusterFallbackGate
