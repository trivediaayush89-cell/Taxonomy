#!/usr/bin/env python3
"""Empirical CPU ONNX model benchmark for Taxonomy Semantic Brain v2 (Phase 0).

Benchmarks candidate bi-encoders, zero-shot NLI verifiers, and Stage-2 cross-encoder
rerankers on a 45-prompt Model-Selection Dev Set (strictly disjoint from both the
training corpus and the locked blind eval suite).

Never commits or reads external network; inspects local model caches under
TAXONOMY_MODELS_DIR or ~/.gemini/taxonomy/models.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from taxonomy.indexer import SkillIndexer
from taxonomy.schema import FRONTMATTER_REGEX


def _find_local_model_dir(model_id: str) -> Optional[Path]:
    hf_folder = f"models--{model_id.replace('/', '--')}"
    short_name = model_id.split("/")[-1]
    onnx_candidates = (
        "onnx/model_int8.onnx",
        "onnx/model_quantized.onnx",
        "model_optimized.onnx",
        "onnx/model.onnx",
        "model.onnx",
    )
    roots: List[Path] = []
    if os.getenv("TAXONOMY_MODELS_DIR"):
        roots.append(Path(os.getenv("TAXONOMY_MODELS_DIR")).expanduser())
    roots.append(Path("~/.gemini/taxonomy/models").expanduser())

    def _valid(d: Path) -> Optional[Path]:
        if not d.is_dir() or not (d / "tokenizer.json").is_file():
            return None
        for rel in onnx_candidates:
            if (d / rel).is_file():
                return d
        return None

    for root in roots:
        if not root.is_dir():
            continue
        direct = _valid(root / short_name)
        if direct is not None:
            return direct
        snaps = root / hf_folder / "snapshots"
        if snaps.is_dir():
            for snap in sorted(snaps.iterdir(), reverse=True):
                v = _valid(snap)
                if v is not None:
                    return v
    return None

# 45-prompt Model-Selection Dev Set (STRICTLY DISJOINT from blind eval & training sets)
DEV_CODING_CASES: List[Tuple[str, Set[str]]] = [
    ("Audit this FastAPI endpoint for SQL injection, XSS, and leaked secrets", {"gstack-cso", "gstack-review", "code-review"}),
    ("Rewrite our onboarding email so it loses the stiff robotic LLM phrasing", {"pstack-unslop", "technical-writing"}),
    ("Remove noisy inline comments that just restate the next line of code", {"no-comments"}),
    ("Check what downstream webhooks and callers break if I drop this table", {"blast-radius", "gstack-review"}),
    ("Wrap up my branch status and open questions so a colleague can continue tomorrow", {"handoff", "gstack-context-save"}),
    ("Summarize recent git commits and PR changes from Tuesday so I get caught up", {"ketchup", "gstack-retro", "retro"}),
    ("Build a quick disposable HTML prototype to validate our multi-step form flow", {"prototype", "gstack-design-html"}),
    ("Should we pick RabbitMQ or SQS for delayed retries in our notification worker?", {"codebase-design", "domain-modeling", "architect", "gstack-plan-eng-review"}),
    ("Generate a printable PDF compliance report from this incident markdown doc", {"gstack-make-pdf", "gstack-document-generate"}),
    ("Split this technical RFC into sequential vertical implementation tickets", {"to-tickets", "prd-to-issues", "gstack-spec"}),
    ("Trace why the Celery worker hangs indefinitely when Redis reconnects", {"diagnosing-bugs", "systematic-debugging", "gstack-investigate"}),
    ("Write failing unit tests first for the webhook signature verifier before coding", {"tdd", "pstack-tdd", "test-driven-development"}),
    ("Examine this feature branch diff for concurrency bugs and missing error paths", {"code-review", "gstack-review"}),
    ("Draft a clean GitHub pull request summary with scope and verification steps", {"pr", "gstack-ship"}),
    ("Design an automated scheduled cron workflow that sends daily digest alerts", {"automation"}),
    ("Rebase this stale month-old PR onto main and verify commits via range-diff", {"gstack-modernize", "gstack-port"}),
    ("Log every autonomous architectural decision into a clean TSV evidence trail", {"show-me-your-work"}),
    ("Create a structured questionnaire so stakeholders can answer open scaling constraints", {"to-questionnaire", "grill-me"}),
    ("Establish a preregistered pilot benchmark with clear stop rules before spending API budget", {"gstack-eval-plan", "benchmark-checklist"}),
    ("Improve our React dashboard visual alignment, card elevation, and spacing balance", {"impeccable", "unslop", "frontend-ui-engineering", "gstack-design-review"}),
    ("Make drawer open and close transitions snap naturally with spring easing", {"animate", "emil-design-eng", "gstack-design-motion"}),
    ("Eliminate slow waterfall data fetches in our Next.js App Router server components", {"vercel-react-best-practices", "frontend-ui-engineering"}),
    ("Run real pytest, ruff, and typecheck verification before marking the release ready", {"engineering-quality-gate", "gstack-build-check", "verification-before-completion"}),
    ("Stress-test my event sourcing assumptions with hard skeptical questions", {"grill-me", "grilling", "interrogate"}),
    ("Wait, nobody followed that last architectural explanation — simplify and re-pitch it", {"wait-what", "bro", "in-your-own-words"}),
]

DEV_SLANG_CASES: List[Tuple[str, Set[str]]] = [
    ("man this db query is crawling and locking every worker thread", {"diagnosing-bugs", "systematic-debugging", "gstack-investigate"}),
    ("something broke in staging after we merged, API returns 500s everywhere", {"diagnosing-bugs", "gstack-canary", "gstack-investigate"}),
    ("this React page looks super amateurish and cluttered, clean it up", {"unslop", "impeccable", "gstack-design-review"}),
    ("help me figure out why everyone avoids touching this legacy billing module", {"why", "how", "wayfinder", "improve-codebase-architecture"}),
    ("walk me through how the payment webhook dispatcher is organized before I plan edits", {"how", "wayfinder", "code-mentor", "research"}),
]

DEV_TRAP_CASES: List[Tuple[str, str]] = [
    ("nli_world", "Who was the chief architect of the Alhambra palace in Granada?"),
    ("nli_world", "How do air traffic controllers manage runway triage during severe storms?"),
    ("nli_world", "Did classic stop-motion studios animate clay figurines frame by frame?"),
    ("nli_world", "Has museum cataloging automation improved archival retrieval speeds?"),
    ("nli_world", "My toddler calls her lumpy morning oatmeal unslop and refuses spoons"),
    ("nli_world", "Which concert arena hosts the loudest rock shows in Chicago?"),
    ("nli_world", "Do marine biologists recall dolphin pods migrating past Monterey?"),
    ("nli_world", "Could you pass the spicy ketchup bottle from the fridge?"),
    ("nli_world", "Why do backyard grills char sourdough flatbread faster than ovens?"),
    ("nli_meta", "Draft a concise prompt I can copy into chat so an assistant checks grammar clearly"),
]

DEV_DEFERRAL_CASES: List[str] = [
    "Hold off on editing any source files right now, just walk me through the token refresh module",
    "Just trace why the SQLAlchemy query locks rows without writing any migration or test yet",
    "Don't touch tests or open a PR yet — merely tell me if this config flag looks valid",
    "Could you check if we already pushed the hotfix tag to upstream?",
    "Any obvious flaws in this two-sentence idea before we spend time designing it?",
]


def _get_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        psapi = ctypes.WinDLL("psapi")
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0)
    return 0.0


def _resolve_onnx_candidate(model_dir: Path) -> Optional[Path]:
    for rel in (
        "onnx/model_int8.onnx",
        "onnx/model_quantized.onnx",
        "model_optimized.onnx",
        "onnx/model.onnx",
        "model.onnx",
    ):
        p = model_dir / rel
        if p.is_file():
            return p
    return None


def _make_session(model_file: Path, threads: int = 6) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    except Exception:
        pass
    return ort.InferenceSession(str(model_file), sess_options=opts, providers=["CPUExecutionProvider"])


def _simple_skill_profile(sk: Any) -> str:
    body = ""
    if sk.path:
        sf = sk.path if sk.path.name == "SKILL.md" else sk.path / "SKILL.md"
        if sf.is_file():
            raw = sf.read_text(encoding="utf-8", errors="ignore")
            m = FRONTMATTER_REGEX.match(raw)
            b = raw[m.end():] if m else raw
            lines = [
                ln.strip() for ln in b.splitlines()
                if ln.strip() and not ln.strip().startswith(("```", "---", "<!--"))
            ]
            # Skip repeated gstack preamble lines naively for quick Phase-0 baseline
            filtered = [
                ln for ln in lines
                if "preamble" not in ln.lower() and "telemetry" not in ln.lower() and "_BRANCH" not in ln
            ]
            body = " ".join(filtered)[:450]
    tags = ", ".join(t for t in sk.tags[:8] if len(t.split("-")) <= 2)
    return f"{sk.name.replace('-', ' ')} [{sk.category}]: {sk.description} Tags: {tags}. {body}".strip()[:850]


def benchmark_biencoder(model_id: str, skills: Sequence[Any], profiles: Sequence[str]) -> Dict[str, Any]:
    mdir = _find_local_model_dir(model_id)
    if mdir is None:
        return {"model_id": model_id, "status": "not_found"}
    mfile = _resolve_onnx_candidate(mdir)
    if mfile is None:
        return {"model_id": model_id, "status": "no_onnx"}

    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8")) if (mdir / "config.json").is_file() else {}
    is_nomic = "nomic" in model_id.lower()
    is_arctic = "arctic" in model_id.lower()
    sess = _make_session(mfile)
    in_names = {i.name for i in sess.get_inputs()}
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=192)

    def _run_batch(texts: Sequence[str], prefix: str = "") -> np.ndarray:
        prefixed = [f"{prefix}{t}" for t in texts] if prefix else list(texts)
        encs = tok.encode_batch(prefixed)
        mlen = min(192, max(len(e.ids) for e in encs))
        n = len(encs)
        ids = np.zeros((n, mlen), dtype=np.int64)
        mask = np.zeros((n, mlen), dtype=np.int64)
        tids = np.zeros((n, mlen), dtype=np.int64)
        for r, enc in enumerate(encs):
            ln = min(mlen, len(enc.ids))
            ids[r, :ln] = enc.ids[:ln]
            mask[r, :ln] = enc.attention_mask[:ln]
            tids[r, :ln] = enc.type_ids[:ln]
        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feeds["token_type_ids"] = tids
        out = sess.run(None, feeds)[0]
        if out.ndim == 3:
            if is_nomic:
                m_f = mask.astype(np.float32)[..., None]
                pooled = (out.astype(np.float32) * m_f).sum(axis=1) / np.maximum(m_f.sum(axis=1), 1e-9)
            else:
                pooled = out[:, 0, :].astype(np.float32)
        else:
            pooled = out.astype(np.float32)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-12)

    doc_prefix = "search_document: " if is_nomic else ""
    q_prefix = (
        "search_query: "
        if is_nomic
        else ("Represent this sentence for searching relevant passages: " if is_arctic else "")
    )

    doc_vecs_list = []
    for i in range(0, len(profiles), 32):
        doc_vecs_list.append(_run_batch(profiles[i:i + 32], prefix=doc_prefix))
    doc_mat = np.vstack(doc_vecs_list)
    skill_names = [s.name for s in skills]

    # Warmup
    _run_batch(["warmup query latency"], prefix=q_prefix)

    lat1: List[float] = []
    lat4: List[float] = []
    rec5 = 0
    rec10 = 0
    mrr5_sum = 0.0
    coding_eval = DEV_CODING_CASES + DEV_SLANG_CASES
    for prompt, expected in coding_eval:
        t0 = time.perf_counter()
        qv = _run_batch([prompt], prefix=q_prefix)[0]
        lat1.append((time.perf_counter() - t0) * 1000.0)
        sims = doc_mat @ qv
        top_idx = np.argsort(-sims)[:10]
        top_names = [skill_names[j] for j in top_idx]
        if set(top_names[:5]) & expected:
            rec5 += 1
        if set(top_names[:10]) & expected:
            rec10 += 1
        for rank, nm in enumerate(top_names[:5], start=1):
            if nm in expected:
                mrr5_sum += 1.0 / rank
                break

    for i in range(5):
        t0 = time.perf_counter()
        _run_batch(["clause one api", "clause two debug", "clause three test", "clause four pr"], prefix=q_prefix)
        lat4.append((time.perf_counter() - t0) * 1000.0)

    n = len(coding_eval)
    return {
        "model_id": model_id,
        "status": "ok",
        "dim": int(doc_mat.shape[1]),
        "file": str(mfile.relative_to(mdir)),
        "b1_p50_ms": round(statistics.median(lat1), 2),
        "b4_p50_ms": round(statistics.median(lat4), 2),
        "recall_at_5": round(rec5 / n, 4),
        "recall_at_10": round(rec10 / n, 4),
        "mrr_at_5": round(mrr5_sum / n, 4),
    }


def benchmark_nli(model_id: str) -> Dict[str, Any]:
    mdir = _find_local_model_dir(model_id)
    if mdir is None:
        return {"model_id": model_id, "status": "not_found"}
    mfile = _resolve_onnx_candidate(mdir)
    if mfile is None:
        return {"model_id": model_id, "status": "no_onnx"}

    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): str(v).lower() for k, v in (cfg.get("id2label") or {}).items()}
    ent_idx = next((k for k, v in id2label.items() if "entail" in v), None)
    con_idx = next((k for k, v in id2label.items() if "contradict" in v), None)
    if ent_idx is None:
        return {"model_id": model_id, "status": f"bad_id2label:{id2label}"}

    sess = _make_session(mfile)
    in_names = {i.name for i in sess.get_inputs()}
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=128)

    hyps = [
        "This example is software programming.",
        "This example is non-programming everyday life, history, entertainment, or trivia.",
        "This example tells someone not to edit or write code yet.",
        "This example asks to write a prompt or ask about chat status.",
    ]

    def _score_triplets(prompt: str) -> List[float]:
        pairs = [(prompt, h) for h in hyps]
        encs = tok.encode_batch(pairs)
        mlen = min(128, max(len(e.ids) for e in encs))
        n_h = len(hyps)
        ids = np.zeros((n_h, mlen), dtype=np.int64)
        mask = np.zeros((n_h, mlen), dtype=np.int64)
        tids = np.zeros((n_h, mlen), dtype=np.int64)
        for r, enc in enumerate(encs):
            ln = min(mlen, len(enc.ids))
            ids[r, :ln] = enc.ids[:ln]
            mask[r, :ln] = enc.attention_mask[:ln]
            tids[r, :ln] = enc.type_ids[:ln]
        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feeds["token_type_ids"] = tids
        logits = sess.run(None, feeds)[0]
        if con_idx is not None:
            return [float(logits[r, ent_idx] - logits[r, con_idx]) for r in range(n_h)]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        return [float(probs[r, ent_idx]) for r in range(n_h)]

    _score_triplets("warmup nli prompt")
    lats: List[float] = []
    pos_scores: List[float] = []
    trap_scores: List[float] = []
    correct = 0
    total = 0

    for prompt, _ in (DEV_CODING_CASES + DEV_SLANG_CASES):
        t0 = time.perf_counter()
        s_code, s_world, s_defer, s_meta = _score_triplets(prompt)
        lats.append((time.perf_counter() - t0) * 1000.0)
        pos_scores.append(s_code - max(s_world, s_meta))
        total += 1
        if s_code >= max(s_world, s_meta) and s_code > -1.0:
            correct += 1

    for kind, prompt in DEV_TRAP_CASES:
        t0 = time.perf_counter()
        s_code, s_world, _s_defer, s_meta = _score_triplets(prompt)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if kind == "nli_world":
            trap_scores.append(s_code - s_world)
            total += 1
            if s_world > s_code or s_code < 0.0:
                correct += 1
        else:
            trap_scores.append(s_code - max(s_world, s_meta))
            total += 1
            if max(s_world, s_meta) >= s_code or s_meta > 0.0:
                correct += 1

    for prompt in DEV_DEFERRAL_CASES:
        s_code, _s_world, s_defer, s_meta = _score_triplets(prompt)
        total += 1
        if max(s_defer, s_meta) >= 0.0 or max(s_defer, s_meta) >= s_code:
            correct += 1

    return {
        "model_id": model_id,
        "status": "ok",
        "id2label": id2label,
        "file": str(mfile.relative_to(mdir)),
        "b4_p50_ms": round(statistics.median(lats), 2),
        "accuracy": round(correct / max(1, total), 4),
        "correct": correct,
        "total": total,
        "coding_ec_margin_mean": round(statistics.mean(pos_scores), 3),
        "trap_ec_margin_mean": round(statistics.mean(trap_scores), 3),
    }


def benchmark_reranker(
    model_id: str,
    skills: Sequence[Any],
    profiles: Sequence[str],
    top8_by_prompt: Dict[str, List[int]],
) -> Dict[str, Any]:
    mdir = _find_local_model_dir(model_id)
    if mdir is None:
        return {"model_id": model_id, "status": "not_found"}
    mfile = _resolve_onnx_candidate(mdir)
    if mfile is None:
        return {"model_id": model_id, "status": "no_onnx"}

    cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8")) if (mdir / "config.json").is_file() else {}
    id2label = {int(k): str(v).lower() for k, v in (cfg.get("id2label") or {}).items()}
    ent_idx = next((k for k, v in id2label.items() if "entail" in v), None)
    con_idx = next((k for k, v in id2label.items() if "contradict" in v), None)

    sess = _make_session(mfile)
    in_names = {i.name for i in sess.get_inputs()}
    tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(max_length=128)

    def _score_pairs(query: str, docs: Sequence[str]) -> List[float]:
        pairs = [(query, d[:480]) for d in docs]
        encs = tok.encode_batch(pairs)
        mlen = min(128, max(len(e.ids) for e in encs))
        n = len(encs)
        ids = np.zeros((n, mlen), dtype=np.int64)
        mask = np.zeros((n, mlen), dtype=np.int64)
        tids = np.zeros((n, mlen), dtype=np.int64)
        for r, enc in enumerate(encs):
            ln = min(mlen, len(enc.ids))
            ids[r, :ln] = enc.ids[:ln]
            mask[r, :ln] = enc.attention_mask[:ln]
            tids[r, :ln] = enc.type_ids[:ln]
        feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in in_names:
            feeds["token_type_ids"] = tids
        out = sess.run(None, feeds)[0]
        if out.ndim == 2 and out.shape[1] >= 2 and ent_idx is not None and con_idx is not None:
            logits = out[:, ent_idx] - out[:, con_idx]
        elif out.ndim == 2:
            logits = out[:, 0]
        else:
            logits = out.reshape(-1)
        return [float(x) for x in logits]

    _score_pairs("warmup query", [profiles[i] for i in range(8)])

    lats: List[float] = []
    top1 = 0
    top3 = 0
    mrr_sum = 0.0
    coding_maxes: List[float] = []
    trap_maxes: List[float] = []

    coding_eval = DEV_CODING_CASES + DEV_SLANG_CASES
    for prompt, expected in coding_eval:
        cands = top8_by_prompt[prompt]
        docs = [profiles[i] for i in cands]
        t0 = time.perf_counter()
        logits = _score_pairs(prompt, docs)
        lats.append((time.perf_counter() - t0) * 1000.0)
        ranked = [skills[cands[r]].name for r in np.argsort(-np.array(logits))]
        coding_maxes.append(max(logits))
        if ranked[0] in expected:
            top1 += 1
        if set(ranked[:3]) & expected:
            top3 += 1
        for rank, nm in enumerate(ranked[:5], start=1):
            if nm in expected:
                mrr_sum += 1.0 / rank
                break

    for _, prompt in DEV_TRAP_CASES:
        cands = top8_by_prompt[prompt]
        docs = [profiles[i] for i in cands]
        t0 = time.perf_counter()
        logits = _score_pairs(prompt, docs)
        lats.append((time.perf_counter() - t0) * 1000.0)
        trap_maxes.append(max(logits))

    n = len(coding_eval)
    sep = (statistics.mean(coding_maxes) - statistics.mean(trap_maxes)) / max(
        0.1, statistics.pstdev(coding_maxes + trap_maxes)
    )
    return {
        "model_id": model_id,
        "status": "ok",
        "file": str(mfile.relative_to(mdir)),
        "b8_p50_ms": round(statistics.median(lats), 2),
        "top1": round(top1 / n, 4),
        "top3": round(top3 / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "coding_mean_logit": round(statistics.mean(coding_maxes), 3),
        "trap_mean_logit": round(statistics.mean(trap_maxes), 3),
        "separation_z": round(sep, 3),
    }


def main() -> None:
    idx = SkillIndexer()
    idx.scan()
    skills = [s for s in sorted(idx.all_skills, key=lambda x: x.name) if s.status != "deprecated"]
    profiles = [_simple_skill_profile(s) for s in skills]
    print(f"Loaded {len(skills)} live skills | Initial RSS: {_get_rss_mb():.1f} MB")

    # 1. Benchmark Bi-Encoders
    bi_candidates = [
        "Qdrant/bge-small-en-v1.5-onnx-Q",
        "Snowflake/snowflake-arctic-embed-s",
        "nomic-ai/nomic-embed-text-v1.5",
    ]
    print("\n=== Bi-Encoder Benchmarks ===")
    bi_results = []
    for mid in bi_candidates:
        res = benchmark_biencoder(mid, skills, profiles)
        bi_results.append(res)
        print(json.dumps(res))

    # Build shared top-8 candidate pool from baseline bge-small for fair Stage-2 comparison
    bge_dir = _find_local_model_dir("Qdrant/bge-small-en-v1.5-onnx-Q")
    top8_by_prompt: Dict[str, List[int]] = {}
    if bge_dir is not None:
        mfile = _resolve_onnx_candidate(bge_dir)
        sess = _make_session(mfile)
        in_names = {i.name for i in sess.get_inputs()}
        tok = Tokenizer.from_file(str(bge_dir / "tokenizer.json"))
        tok.no_padding()
        tok.enable_truncation(max_length=192)

        def _enc(texts: Sequence[str]) -> np.ndarray:
            encs = tok.encode_batch(list(texts))
            mlen = min(192, max(len(e.ids) for e in encs))
            n = len(encs)
            ids = np.zeros((n, mlen), dtype=np.int64)
            mask = np.zeros((n, mlen), dtype=np.int64)
            tids = np.zeros((n, mlen), dtype=np.int64)
            for r, enc in enumerate(encs):
                ln = min(mlen, len(enc.ids))
                ids[r, :ln] = enc.ids[:ln]
                mask[r, :ln] = enc.attention_mask[:ln]
                tids[r, :ln] = enc.type_ids[:ln]
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in in_names:
                feeds["token_type_ids"] = tids
            out = sess.run(None, feeds)[0][:, 0, :].astype(np.float32)
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

        dmat = np.vstack([_enc(profiles[i:i + 32]) for i in range(0, len(profiles), 32)])
        all_prompts = [p for p, _ in (DEV_CODING_CASES + DEV_SLANG_CASES)] + [p for _, p in DEV_TRAP_CASES]
        qmat = _enc(all_prompts)
        for p, qv in zip(all_prompts, qmat):
            sims = dmat @ qv
            top8_by_prompt[p] = [int(i) for i in np.argsort(-sims)[:8]]

    print("\n=== NLI Verifier Benchmark ===")
    nli_res = benchmark_nli("Xenova/nli-deberta-v3-xsmall")
    print(json.dumps(nli_res))

    print("\n=== Stage-2 Reranker Benchmarks (batch=8, max_len=128) ===")
    rerank_candidates = [
        "Xenova/ms-marco-MiniLM-L-6-v2",
        "jinaai/jina-reranker-v1-turbo-en",
        "Xenova/bge-reranker-base",
        "Xenova/nli-deberta-v3-xsmall",
    ]
    for mid in rerank_candidates:
        if top8_by_prompt:
            res = benchmark_reranker(mid, skills, profiles, top8_by_prompt)
            print(json.dumps(res))

    print(f"\nFinal RSS: {_get_rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
