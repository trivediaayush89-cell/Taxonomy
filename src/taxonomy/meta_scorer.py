"""Calibrated Probability Meta-Scorer replacing ad-hoc float threshold cascades in SkillResolver.

Pure-Python runtime inference (`math.exp` sigmoid) consuming 10 normalized signals per
candidate skill and emitting calibrated `P(relevant) in [0, 1]` plus clean routing modes
(`abstain`, `shortlist`, `direct`). Weights load from `src/taxonomy/data/semantic_heads_v2.json`
with principled safe defaults when absent.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

META_FEATURE_NAMES: Tuple[str, ...] = (
    "bm25_norm",
    "bm25_hits_norm",
    "max_pos_sim",
    "contrastive_margin",
    "stage2_norm",
    "stage2_margin",
    "p_coding",
    "p_imperative",
    "repo_affinity",
    "online_pref_bias",
)

# Safe fallback weights (prior to / when heads artifact unavailable) matching normalized scales
_DEFAULT_WEIGHTS: Tuple[float, ...] = (1.65, 1.15, 2.20, 2.60, 2.40, 1.10, 1.45, 1.05, 0.45, 0.55)
_DEFAULT_MEANS: Tuple[float, ...] = (0.35, 0.35, 0.48, 0.45, 0.45, 0.15, 0.65, 0.60, 0.0, 0.0)
_DEFAULT_STDS: Tuple[float, ...] = (0.32, 0.30, 0.18, 0.18, 0.28, 0.28, 0.30, 0.30, 0.25, 0.25)
_DEFAULT_BIAS = -0.35


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(40.0, z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-40.0, z))
    return ez / (1.0 + ez)


def extract_meta_features(
    *,
    raw_bm25: float,
    bm25_hits: int,
    max_pos_sim: float,
    contrastive_sim: float,
    stage2_logit: Optional[float],
    runner_up_stage2_logit: Optional[float],
    p_coding: float,
    p_imperative: float,
    repo_affinity: float = 0.0,
    online_pref_bias: float = 0.0,
    stage2_ran: bool = True,
) -> List[float]:
    """Build the canonical 10-element feature vector shared across training & live inference."""
    bm25_norm = max(0.0, min(1.0, float(raw_bm25) / 24.0))
    bm25_hits_norm = max(0.0, min(1.0, float(bm25_hits) / 5.0))
    pos_sim = max(0.0, min(1.0, float(max_pos_sim)))
    cont_sim = max(0.0, min(1.0, float(contrastive_sim)))
    if stage2_logit is not None:
        # Center Jina/MiniLM cross-encoder logits cleanly around typical good-match range (~-3.0)
        st2_norm = _sigmoid((float(stage2_logit) + 3.0) * 0.65)
        if runner_up_stage2_logit is not None:
            st2_margin = max(-1.0, min(1.0, (float(stage2_logit) - float(runner_up_stage2_logit)) / 4.0))
        else:
            st2_margin = 0.25
    elif stage2_ran:
        # Candidate missed the Stage-2 rerank pool -> penalize rather than inflating above reranked items
        st2_norm = min(0.22, pos_sim * 0.30)
        st2_margin = -0.60
    else:
        st2_norm = max(0.25, min(0.85, (pos_sim - 0.32) / 0.45))
        st2_margin = 0.0
    p_cod = max(0.0, min(1.0, float(p_coding)))
    p_imp = max(0.0, min(1.0, float(p_imperative)))
    rep = max(-0.5, min(1.0, float(repo_affinity)))
    onl = max(-0.5, min(1.0, float(online_pref_bias) / 1.5))
    return [bm25_norm, bm25_hits_norm, pos_sim, cont_sim, st2_norm, st2_margin, p_cod, p_imp, rep, onl]


@dataclass(frozen=True)
class MetaDecision:
    dispatch_mode: str  # "abstain", "shortlist", "direct"
    confidence: str     # "none", "low", "medium", "high"
    confidence_score: float
    abstained: bool
    abstention_reason: Optional[str] = None


class CalibratedMetaScorer:
    """Calibrated binary relevance probability scorer (`P(relevant) in [0, 1]`)."""

    def __init__(self, weights_path: Optional[Path] = None):
        override = os.getenv("TAXONOMY_HEADS_PATH", "").strip()
        self.weights_path = weights_path or (
            Path(override).expanduser()
            if override
            else Path(__file__).resolve().parent / "data" / "semantic_heads_v2.json"
        )
        self.weights: List[float] = list(_DEFAULT_WEIGHTS)
        self.means: List[float] = list(_DEFAULT_MEANS)
        self.stds: List[float] = list(_DEFAULT_STDS)
        self.bias: float = _DEFAULT_BIAS
        self.temperature: float = 1.0
        self.abstain_thresh: float = 0.36
        self.direct_thresh: float = 0.86
        self.direct_margin_p: float = 0.14
        self._load()

    def _load(self) -> None:
        if not self.weights_path.is_file():
            return
        try:
            raw = json.loads(self.weights_path.read_text(encoding="utf-8"))
            meta = raw.get("meta_scorer", {}) if isinstance(raw, dict) else {}
            if not meta:
                return
            w = [float(x) for x in meta.get("weights", [])]
            m = [float(x) for x in meta.get("means", [])]
            s = [max(1e-4, float(x)) for x in meta.get("stds", [])]
            if len(w) == len(META_FEATURE_NAMES) and len(m) == len(w) and len(s) == len(w):
                self.weights = w
                self.means = m
                self.stds = s
                self.bias = float(meta.get("bias", _DEFAULT_BIAS))
                self.temperature = max(0.25, float(meta.get("temperature", 1.0)))
                self.abstain_thresh = float(meta.get("abstain_thresh", self.abstain_thresh))
                self.direct_thresh = float(meta.get("direct_thresh", self.direct_thresh))
                self.direct_margin_p = float(meta.get("direct_margin_p", self.direct_margin_p))
        except Exception:
            pass

    def predict_prob(self, features: Sequence[float]) -> float:
        z = self.bias
        for val, w, mean, std in zip(features, self.weights, self.means, self.stds):
            z += w * ((float(val) - mean) / std)
        return round(_sigmoid(z / self.temperature), 4)

    def decide_routing(
        self,
        *,
        top_prob: float,
        runner_up_prob: float,
        top_bm25: float,
        top_bm25_hits: int,
        top_pos_sim: float,
        top_contrastive: float,
        p_coding: float,
        same_cluster_tie: bool,
        soft_rescue_candidate: bool,
        explicit_override: bool,
        force_route: bool = False,
        allow_low_confidence: bool = False,
        n_candidates: int = 1,
        stage2_logit_margin: Optional[float] = None,
        stage2_top_logit: Optional[float] = None,
        bm25_threshold: float = 4.0,
        max_eligible_bm25: Optional[float] = None,
        p_imperative: Optional[float] = None,
    ) -> MetaDecision:
        """Map calibrated probability & margin into clean `abstain` / `shortlist` / `direct`."""
        if explicit_override:
            return MetaDecision(dispatch_mode="direct", confidence="high", confidence_score=1.0, abstained=False)

        eff_abstain = self.abstain_thresh + (0.04 if soft_rescue_candidate else 0.0)
        prob_margin = max(0.0, top_prob - runner_up_prob) if n_candidates > 1 else 1.0

        # Weak 1-word BM25 matches below catalog abstention threshold with unverified negative Stage-2
        bm25_ceil = max(top_bm25, max_eligible_bm25) if max_eligible_bm25 is not None else top_bm25
        weak_single_word_bm25 = (
            0.0 < bm25_ceil < bm25_threshold
            and top_bm25_hits <= 1
            and (stage2_top_logit is None or stage2_top_logit < -1.2)
            and 0.64 <= top_contrastive < 0.76
        )

        # Domain/lexical evidence floor preventing pure low-similarity noise from surfacing
        has_minimum_grounding = bool(
            not weak_single_word_bm25
            and (
                (top_bm25_hits >= 2 and top_bm25 >= max(bm25_threshold, 6.0))
                or (top_contrastive >= 0.44 and p_coding >= 0.35)
                or (top_pos_sim >= 0.54 and p_coding >= 0.40)
            )
        )

        # Principled neural-triage rescue for colloquial/slang dev prompts with zero formal keywords
        high_conf_neural_coding = bool(
            not weak_single_word_bm25
            and p_coding >= 0.85
            and (p_imperative is None or p_imperative >= 0.75)
            and top_contrastive >= 0.48
            and top_prob >= 0.21
        )

        # Stage-2 cross-encoder verified rescue for borderline pragmatic prompts with solid semantic alignment
        stage2_verified_rescue = bool(
            not weak_single_word_bm25
            and top_prob >= self.abstain_thresh
            and p_coding >= 0.48
            and top_contrastive >= 0.54
            and stage2_top_logit is not None
            and stage2_top_logit >= -2.6
        )

        # Safety net: clear BM25 threshold or high P(coding)+semantic hit should never falsely abstain
        lexical_coding_floor = bool(
            not soft_rescue_candidate
            and not weak_single_word_bm25
            and (
                (p_coding >= 0.70 and top_bm25 >= max(bm25_threshold, 6.0) and top_bm25_hits >= 2)
                or (p_coding >= 0.85 and top_pos_sim >= 0.50 and top_prob >= max(0.24, eff_abstain - 0.08))
                or (p_coding >= 0.72 and top_pos_sim >= 0.58 and top_prob >= max(0.30, eff_abstain - 0.05))
            )
        )

        if (
            (top_prob < eff_abstain or not has_minimum_grounding or p_coding < 0.28)
            and not high_conf_neural_coding
            and not stage2_verified_rescue
            and not lexical_coding_floor
            and not force_route
            and not allow_low_confidence
        ):
            return MetaDecision(
                dispatch_mode="abstain",
                confidence="low",
                confidence_score=round(min(0.49, top_prob), 2),
                abstained=True,
                abstention_reason=f"calibrated_abstain (P={top_prob:.2f} < {eff_abstain:.2f}, p_coding={p_coding:.2f})",
            )

        # DIRECT requires strong calibrated probability, clear separation (not same-cluster tie), and domain support
        clear_margin = bool(
            n_candidates == 1
            or prob_margin >= self.direct_margin_p
            or (stage2_logit_margin is not None and stage2_logit_margin >= 1.8)
        )
        direct_eligible = bool(
            not same_cluster_tie
            and top_prob >= self.direct_thresh
            and clear_margin
            and p_coding >= 0.62
            and (
                (top_bm25 >= 14.0 and top_bm25_hits >= 2)
                or (top_bm25 >= 9.0 and top_contrastive >= 0.56 and prob_margin >= 0.16)
            )
            and not soft_rescue_candidate
        )
        if direct_eligible:
            return MetaDecision(
                dispatch_mode="direct",
                confidence="high",
                confidence_score=round(min(1.0, max(0.80, top_prob)), 2),
                abstained=False,
            )

        return MetaDecision(
            dispatch_mode="shortlist",
            confidence="medium" if top_prob >= eff_abstain else "low",
            confidence_score=round(max(0.35, min(0.79, top_prob)), 2),
            abstained=False,
        )
