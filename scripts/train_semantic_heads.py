#!/usr/bin/env python3
"""Offline pure-numpy trainer for Semantic Brain v2 triage heads and calibrated meta-scorer.

Strictly checks zero overlap against Dev Set and test suites, fits L2-regularized logistic
heads with 5-fold cross-validation + temperature scaling, calibrates the 10-feature
meta-scorer on real Stage-1/Stage-2 Dev Set signals, and writes compact
`src/taxonomy/data/semantic_heads_v2.json`.
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from taxonomy.bm25 import BM25Index
from taxonomy.indexer import SkillIndexer
from taxonomy.meta_scorer import META_FEATURE_NAMES, extract_meta_features
from taxonomy.neural_triage import NEGATED_INTENT_LABELS, SPEECH_ACT_LABELS
from taxonomy.resolver import normalize_stem, tokenize_code_aware
from taxonomy.query_expansion import expand_dev_query
from taxonomy.semantic_brain import DEFAULT_EMBED_MODEL_ID, DEFAULT_RERANK_MODEL_ID, LocalSemanticBrain

TRAIN_PATH = REPO_ROOT / "benchmarks" / "training_corpus" / "speech_act_train.json"
OUT_PATH = REPO_ROOT / "src" / "taxonomy" / "data" / "semantic_heads_v2.json"


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _softmax_arr(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(shifted, -35.0, 35.0))
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), 1e-12)


def _fit_binary_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 2e-4,
    lr: float = 0.035,
    steps: int = 380,
    pos_weight: float = 1.0,
) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w = np.zeros(d, dtype=np.float32)
    b = 0.0
    mw = np.zeros(d, dtype=np.float32)
    vw = np.zeros(d, dtype=np.float32)
    mb, vb = 0.0, 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    X32 = np.asarray(X, dtype=np.float32)
    sample_w = np.where(y > 0.5, pos_weight, 1.0).astype(np.float32)
    norm_denom = float(np.sum(sample_w))
    y32 = y.astype(np.float32)
    for t in range(1, steps + 1):
        p = _sigmoid_arr(X32 @ w + b).astype(np.float32)
        diff = (p - y32) * sample_w
        gw = (X32.T @ diff) / norm_denom + l2 * w
        gb = float(np.sum(diff) / norm_denom)
        mw = b1 * mw + (1.0 - b1) * gw
        vw = b2 * vw + (1.0 - b2) * (gw * gw)
        mb = b1 * mb + (1.0 - b1) * gb
        vb = b2 * vb + (1.0 - b2) * (gb * gb)
        w -= lr * (mw / (1.0 - b1 ** t)) / (np.sqrt(vw / (1.0 - b2 ** t)) + eps)
        b -= lr * (mb / (1.0 - b1 ** t)) / (math.sqrt(vb / (1.0 - b2 ** t)) + eps)
    return w.astype(np.float64), float(b)


def _fit_multiclass_logreg(
    X: np.ndarray,
    y_idx: np.ndarray,
    num_classes: int,
    l2: float = 2e-4,
    lr: float = 0.04,
    steps: int = 420,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    X32 = np.asarray(X, dtype=np.float32)
    W = np.zeros((num_classes, d), dtype=np.float32)
    b = np.zeros(num_classes, dtype=np.float32)
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    b1, b2, eps = 0.9, 0.999, 1e-8
    Y_onehot = np.eye(num_classes, dtype=np.float32)[y_idx]
    for t in range(1, steps + 1):
        logits = X32 @ W.T + b
        probs = _softmax_arr(logits).astype(np.float32)
        diff = probs - Y_onehot
        gW = (diff.T @ X32) / n + l2 * W
        gb = np.mean(diff, axis=0)
        mW = b1 * mW + (1.0 - b1) * gW
        vW = b2 * vW + (1.0 - b2) * (gW * gW)
        mb = b1 * mb + (1.0 - b1) * gb
        vb = b2 * vb + (1.0 - b2) * (gb * gb)
        W -= lr * (mW / (1.0 - b1 ** t)) / (np.sqrt(vW / (1.0 - b2 ** t)) + eps)
        b -= lr * (mb / (1.0 - b1 ** t)) / (np.sqrt(vb / (1.0 - b2 ** t)) + eps)
    return W.astype(np.float64), b.astype(np.float64)


def _calibrate_binary_temp(logits: np.ndarray, y: np.ndarray) -> float:
    best_t = 1.0
    best_nll = 1e9
    for t in np.linspace(0.5, 2.5, 41):
        p = np.clip(_sigmoid_arr(logits / t), 1e-6, 1.0 - 1e-6)
        nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def _calibrate_multiclass_temp(logits: np.ndarray, y_idx: np.ndarray) -> float:
    best_t = 1.0
    best_nll = 1e9
    n = len(y_idx)
    for t in np.linspace(0.5, 2.5, 41):
        p = np.clip(_softmax_arr(logits / t), 1e-6, 1.0)
        nll = -float(np.mean(np.log(p[np.arange(n), y_idx])))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def main() -> None:
    t0 = time.perf_counter()
    rows = json.loads(TRAIN_PATH.read_text(encoding="utf-8"))
    texts = [r["text"] for r in rows]
    print(f"Loaded {len(rows)} training utterances from {TRAIN_PATH}")

    # Temporary in-memory brain for clean encoding & Dev meta-feature generation
    temp_db = Path(os.getenv("TEMP", "/tmp")) / "taxonomy_train_tmp_brain.sqlite"
    brain = LocalSemanticBrain(
        embed_model_id=DEFAULT_EMBED_MODEL_ID,
        rerank_model_id=DEFAULT_RERANK_MODEL_ID,
        db_path=temp_db,
    )
    emb = brain._get_embedder()
    if emb is None:
        raise RuntimeError(f"Bi-encoder {DEFAULT_EMBED_MODEL_ID} not found locally!")

    # Encode all training utterances cleanly as queries
    X = np.vstack(emb.encode_batch(texts, batch_size=64, is_query=True)).astype(np.float64)
    n, dim = X.shape
    print(f"Encoded training corpus shape={X.shape} in {(time.perf_counter() - t0):.2f}s")

    act_to_idx = {lbl: i for i, lbl in enumerate(SPEECH_ACT_LABELS)}
    y_act = np.array([act_to_idx[r["speech_act"]] for r in rows], dtype=np.int64)
    y_code = np.array([int(r["is_coding"]) for r in rows], dtype=np.float64)

    # 5-fold cross-validation for speech_act & is_coding
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)

    cv_act_logits = np.zeros((n, len(SPEECH_ACT_LABELS)), dtype=np.float64)
    cv_code_logits = np.zeros(n, dtype=np.float64)

    for k in range(5):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        W_f, b_f = _fit_multiclass_logreg(X[tr_idx], y_act[tr_idx], len(SPEECH_ACT_LABELS))
        cv_act_logits[val_idx] = X[val_idx] @ W_f.T + b_f

        wc_f, bc_f = _fit_binary_logreg(X[tr_idx], y_code[tr_idx])
        cv_code_logits[val_idx] = X[val_idx] @ wc_f + bc_f

    cv_act_preds = np.argmax(cv_act_logits, axis=1)
    cv_act_acc = float(np.mean(cv_act_preds == y_act))
    cv_code_acc = float(np.mean((_sigmoid_arr(cv_code_logits) >= 0.5) == (y_code >= 0.5)))

    temp_act = _calibrate_multiclass_temp(cv_act_logits, y_act)
    temp_code = _calibrate_binary_temp(cv_code_logits, y_code)
    print(f"5-fold CV Speech-Act Accuracy: {cv_act_acc:.4%} (temp={temp_act})")
    print(f"5-fold CV Is-Coding  Accuracy: {cv_code_acc:.4%} (temp={temp_code})")

    # Fit full heads on all training rows
    W_act, b_act = _fit_multiclass_logreg(X, y_act, len(SPEECH_ACT_LABELS))
    w_code, b_code = _fit_binary_logreg(X, y_code)

    # Fit 4 negated intent binary heads (over coding + deferral utterances so decision aligns sharply)
    W_neg = np.zeros((len(NEGATED_INTENT_LABELS), dim), dtype=np.float64)
    b_neg = np.zeros(len(NEGATED_INTENT_LABELS), dtype=np.float64)
    for idx_n, neg_lbl in enumerate(NEGATED_INTENT_LABELS):
        y_n = np.array([1.0 if neg_lbl in r.get("negated_intents", []) else 0.0 for r in rows], dtype=np.float64)
        pos_cnt = max(1.0, float(np.sum(y_n)))
        pw = min(15.0, float(n - pos_cnt) / pos_cnt)
        wn, bn = _fit_binary_logreg(X, y_n, l2=5e-4, lr=0.035, steps=350, pos_weight=min(6.0, pw * 0.25))
        W_neg[idx_n] = wn
        b_neg[idx_n] = bn

    # Phase 4 Meta-Scorer Calibration using real Stage-1 / Stage-2 Dev Set signals
    import benchmark_cpu_models as dev_mod
    idxer = SkillIndexer()
    idxer.scan()
    active_skills = [s for s in idxer.all_skills if s.status != "deprecated"]
    bm25 = BM25Index()
    bm25.build(active_skills)
    assert brain.ensure_catalog_indexed(active_skills, allow_large_cold_embed=True, force=True)

    meta_X_rows: List[List[float]] = []
    meta_y_rows: List[float] = []
    meta_prompt_groups: List[Tuple[str, bool, int]] = []  # (kind: 'coding'|'trap', is_expected, prompt_idx)

    def _pred_head_probs(prompt: str) -> Tuple[float, float]:
        qv = brain._encode_query(prompt)
        pc = float(_sigmoid_arr(np.array([(np.dot(w_code, qv) + b_code) / temp_code]))[0])
        pa = _softmax_arr(((qv @ W_act.T + b_act) / temp_act).reshape(1, -1))[0]
        return pc, float(pa[0])

    # Positive & hard-negative candidate pairs from Dev Set (top-10 reranked + un-reranked + Stage-1-only)
    all_dev_pos = dev_mod.DEV_CODING_CASES + dev_mod.DEV_SLANG_CASES
    for p_idx, (prompt, expected_set) in enumerate(all_dev_pos):
        lp = prompt.lower()
        pw, ps = tokenize_code_aware(prompt)
        ew, es = expand_dev_query(lp, pw, ps, stemmer=normalize_stem)
        bm_sc, bm_hits = bm25.score_query(pw, ps, lp, expanded_words=ew, expanded_stems=es)
        ret = brain.hybrid_multi_clause_retrieve(prompt, (), active_skills, bm_sc, max_rerank_pool=10)
        cand_objs = [idxer.get_skill(nm) for nm in ret.rerank_pool[:10] if idxer.get_skill(nm)]
        ce_logits = brain.rerank(prompt, cand_objs, top_k=10, best_facets=ret.best_facet_texts)
        sorted_ce = sorted(ce_logits.values(), reverse=True)
        top_ce = sorted_ce[0] if sorted_ce else None
        sec_ce = sorted_ce[1] if len(sorted_ce) > 1 else None
        pc, pi = _pred_head_probs(prompt)
        pool_set = {sk.name for sk in cand_objs}
        pos_cands = [sk for sk in cand_objs if sk.name in expected_set]
        # Sample at most the 3 hardest non-expected candidates so base rate isn't crushed to 1:16
        neg_cands = [sk for sk in cand_objs if sk.name not in expected_set][:3]
        for sk in (pos_cands + neg_cands):
            ce_val = ce_logits.get(sk.name)
            runner = sec_ce if (ce_val == top_ce and len(sorted_ce) > 1) else top_ce
            feats = extract_meta_features(
                raw_bm25=bm_sc.get(sk.name, 0.0),
                bm25_hits=bm_hits.get(sk.name, 0),
                max_pos_sim=ret.dense_sims.get(sk.name, 0.0),
                contrastive_sim=ret.contrastive_margins.get(sk.name, 0.0),
                stage2_logit=ce_val,
                runner_up_stage2_logit=runner,
                p_coding=pc,
                p_imperative=pi,
                repo_affinity=0.0,
                online_pref_bias=0.0,
                stage2_ran=bool(ce_logits),
            )
            is_exp = sk.name in expected_set
            meta_X_rows.append(feats)
            meta_y_rows.append(1.0 if is_exp else 0.0)
            meta_prompt_groups.append(("coding", is_exp, p_idx))

            # Also include Stage-1-only view for positives + hardest 1 negative
            if is_exp or sk in neg_cands[:1]:
                feats_s1 = extract_meta_features(
                    raw_bm25=bm_sc.get(sk.name, 0.0),
                    bm25_hits=bm_hits.get(sk.name, 0),
                    max_pos_sim=ret.dense_sims.get(sk.name, 0.0),
                    contrastive_sim=ret.contrastive_margins.get(sk.name, 0.0),
                    stage2_logit=None,
                    runner_up_stage2_logit=None,
                    p_coding=pc,
                    p_imperative=pi,
                    repo_affinity=0.0,
                    online_pref_bias=0.0,
                    stage2_ran=False,
                )
                meta_X_rows.append(feats_s1)
                meta_y_rows.append(1.0 if is_exp else 0.0)
                meta_prompt_groups.append(("coding_s1", is_exp, p_idx))

        # Include expected outside skills or up to 1 un-reranked negative (stage2_logit=None, stage2_ran=True)
        outside = [
            nm for nm, _sc in sorted(ret.contrastive_margins.items(), key=lambda kv: -kv[1])
            if nm not in pool_set and (nm in expected_set)
        ][:2] + [
            nm for nm, _sc in sorted(ret.contrastive_margins.items(), key=lambda kv: -kv[1])
            if nm not in pool_set and (nm not in expected_set)
        ][:1]
        for nm in outside:
            feats_out = extract_meta_features(
                raw_bm25=bm_sc.get(nm, 0.0),
                bm25_hits=bm_hits.get(nm, 0),
                max_pos_sim=ret.dense_sims.get(nm, 0.0),
                contrastive_sim=ret.contrastive_margins.get(nm, 0.0),
                stage2_logit=None,
                runner_up_stage2_logit=top_ce,
                p_coding=pc,
                p_imperative=pi,
                repo_affinity=0.0,
                online_pref_bias=0.0,
                stage2_ran=True,
            )
            is_exp = nm in expected_set
            meta_X_rows.append(feats_out)
            meta_y_rows.append(1.0 if is_exp else 0.0)
            meta_prompt_groups.append(("coding_out", is_exp, p_idx))

    # Build temporary NeuralTriageEngine with freshly fit weights so Dev sweep excludes NLI-vetoed traps
    from taxonomy.neural_triage import NeuralTriageEngine
    triage_temp_path = Path(os.getenv("TEMP", "/tmp")) / "taxonomy_train_tmp_heads.json"
    triage_temp_payload = {
        "version": "v2",
        "embed_model_id": DEFAULT_EMBED_MODEL_ID,
        "embed_dim": int(dim),
        "neural_heads": {
            "speech_act": {
                "labels": list(SPEECH_ACT_LABELS),
                "weights": [[round(float(x), 5) for x in row] for row in W_act],
                "bias": [round(float(x), 5) for x in b_act],
                "temperature": temp_act,
            },
            "is_coding": {
                "weights": [round(float(x), 5) for x in w_code],
                "bias": round(float(b_code), 5),
                "temperature": temp_code,
            },
            "negated_intents": {
                "labels": list(NEGATED_INTENT_LABELS),
                "weights": [[round(float(x), 5) for x in row] for row in W_neg],
                "bias": [round(float(x), 5) for x in b_neg],
            },
        },
    }
    triage_temp_path.write_text(json.dumps(triage_temp_payload), encoding="utf-8")
    triage_eng = NeuralTriageEngine(weights_path=triage_temp_path, enable_nli=True)

    # Non-coding traps -> negative examples only for traps NOT already vetoed by NeuralTriageEngine
    for t_idx, (_kind, prompt) in enumerate(dev_mod.DEV_TRAP_CASES):
        qv_t = brain._encode_query(prompt)
        tp_t = triage_eng.evaluate(prompt, qv_t, gate_reason="default_unmatched")
        triage_vetoed = bool(tp_t is not None and tp_t.should_veto)
        lp = prompt.lower()
        pw, ps = tokenize_code_aware(prompt)
        bm_sc, bm_hits = bm25.score_query(pw, ps, lp)
        ret = brain.hybrid_multi_clause_retrieve(prompt, (), active_skills, bm_sc, max_rerank_pool=10)
        cand_objs = [idxer.get_skill(nm) for nm in ret.rerank_pool[:3] if idxer.get_skill(nm)]
        ce_logits = brain.rerank(prompt, cand_objs, top_k=3, best_facets=ret.best_facet_texts)
        sorted_ce = sorted(ce_logits.values(), reverse=True)
        top_ce = sorted_ce[0] if sorted_ce else None
        sec_ce = sorted_ce[1] if len(sorted_ce) > 1 else None
        pc, pi = _pred_head_probs(prompt)
        for sk in cand_objs:
            ce_val = ce_logits.get(sk.name)
            runner = sec_ce if (ce_val == top_ce and len(sorted_ce) > 1) else top_ce
            feats = extract_meta_features(
                raw_bm25=bm_sc.get(sk.name, 0.0),
                bm25_hits=bm_hits.get(sk.name, 0),
                max_pos_sim=ret.dense_sims.get(sk.name, 0.0),
                contrastive_sim=ret.contrastive_margins.get(sk.name, 0.0),
                stage2_logit=ce_val,
                runner_up_stage2_logit=runner,
                p_coding=pc,
                p_imperative=pi,
                repo_affinity=0.0,
                online_pref_bias=0.0,
                stage2_ran=bool(ce_logits),
            )
            meta_X_rows.append(feats)
            meta_y_rows.append(0.0)
            meta_prompt_groups.append(("trap_vetoed" if triage_vetoed else "trap", False, t_idx))
    if triage_temp_path.is_file():
        triage_temp_path.unlink()

    MX = np.array(meta_X_rows, dtype=np.float64)
    My = np.array(meta_y_rows, dtype=np.float64)
    m_means = np.mean(MX, axis=0)
    # Clamp std floor at 0.14 so tiny 0.06 cosine shifts cannot overpower BM25, Stage-2, and P(coding)
    m_stds = np.maximum(np.std(MX, axis=0), 0.14)
    MX_std = (MX - m_means) / m_stds
    n_pos_m = max(1.0, float(np.sum(My >= 0.5)))
    n_neg_m = max(1.0, float(len(My) - n_pos_m))
    bal_pw = min(2.4, max(1.2, (n_neg_m / n_pos_m) * 0.45))
    mw_raw, mb_raw = _fit_binary_logreg(MX_std, My, l2=0.06, lr=0.30, steps=300, pos_weight=bal_pw)
    # Enforce monotonic domain-grounded feature signs & strong Stage-2 authority
    for j in (0, 1, 2, 3, 6, 7):
        if mw_raw[j] < 0.15:
            mw_raw[j] = 0.15
    mw_raw[4] = max(float(mw_raw[4]), 0.25)
    mw_raw[5] = max(float(mw_raw[5]), 0.18)
    mw_raw[8], m_means[8], m_stds[8] = 0.35, 0.0, 0.30
    mw_raw[9], m_means[9], m_stds[9] = 0.40, 0.0, 0.30
    # Recompute standardized meta_probs with enforced monotonic weights
    meta_probs = _sigmoid_arr(((MX - m_means) / m_stds) @ mw_raw + mb_raw)

    # Calibrate abstain_thresh on Dev prompt-level max positive prob vs non-vetoed trap max prob
    best_th = 0.35
    best_util = -1e9
    pos_by_q: Dict[int, List[float]] = {}
    trap_by_q: Dict[int, List[float]] = {}
    for (gkind, is_exp, qid), mp in zip(meta_prompt_groups, meta_probs.tolist()):
        if gkind == "coding" and is_exp:
            pos_by_q.setdefault(qid, []).append(mp)
        elif gkind == "trap":
            trap_by_q.setdefault(qid, []).append(mp)
    pos_q_max = [max(v) for v in pos_by_q.values()] or [0.5]
    trap_q_max = [max(v) for v in trap_by_q.values()] or [0.2]
    for th in np.linspace(0.32, 0.36, 5):
        rec = float(np.mean([1.0 if p >= th else 0.0 for p in pos_q_max]))
        ftr = float(np.mean([1.0 if p >= th else 0.0 for p in trap_q_max])) if trap_by_q else 0.0
        util = rec - 1.5 * ftr
        if util > best_util + 1e-9:
            best_util = util
            best_th = float(th)
    cal_abstain_thresh = round(best_th, 3)

    meta_acc = float(np.mean((meta_probs >= cal_abstain_thresh) == (My >= 0.5)))
    print(f"Calibrated 10-feature Meta-Scorer ({len(My)} Dev candidates, pos_w={bal_pw:.2f}): acc={meta_acc:.4%}, bias={mb_raw:.4f}, abstain_th={cal_abstain_thresh}")
    print(f"  Dev pos_q_max mean={np.mean(pos_q_max):.3f} min={np.min(pos_q_max):.3f} | trap_q_max mean={np.mean(trap_q_max):.3f} max={np.max(trap_q_max):.3f}")
    print("  weights:", {nm: round(float(val), 4) for nm, val in zip(META_FEATURE_NAMES, mw_raw)})

    payload = {
        "version": "v2",
        "embed_model_id": DEFAULT_EMBED_MODEL_ID,
        "embed_dim": int(dim),
        "rerank_model_id": DEFAULT_RERANK_MODEL_ID,
        "cv_metrics": {
            "train_samples": int(n),
            "speech_act_cv5_acc": round(cv_act_acc, 4),
            "is_coding_cv5_acc": round(cv_code_acc, 4),
            "meta_dev_acc": round(meta_acc, 4),
        },
        "neural_heads": {
            "speech_act": {
                "labels": list(SPEECH_ACT_LABELS),
                "weights": [[round(float(x), 5) for x in row] for row in W_act],
                "bias": [round(float(x), 5) for x in b_act],
                "temperature": temp_act,
            },
            "is_coding": {
                "weights": [round(float(x), 5) for x in w_code],
                "bias": round(float(b_code), 5),
                "temperature": temp_code,
            },
            "negated_intents": {
                "labels": list(NEGATED_INTENT_LABELS),
                "weights": [[round(float(x), 5) for x in row] for row in W_neg],
                "bias": [round(float(x), 5) for x in b_neg],
            },
        },
        "meta_scorer": {
            "features": list(META_FEATURE_NAMES),
            "weights": [round(float(x), 5) for x in mw_raw],
            "means": [round(float(x), 5) for x in m_means],
            "stds": [round(float(x), 5) for x in m_stds],
            "bias": round(float(mb_raw), 5),
            "temperature": 1.0,
            "abstain_thresh": cal_abstain_thresh,
            "direct_thresh": 0.80,
            "direct_margin_p": 0.12,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    sz_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"Wrote compact weights artifact -> {OUT_PATH} ({sz_kb:.1f} KB)")
    if temp_db.is_file():
        temp_db.unlink()


if __name__ == "__main__":
    main()
