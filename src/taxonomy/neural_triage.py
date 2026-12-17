"""Local CPU Neural Speech-Act, Coding-Domain, Negation Classifier & Borderline NLI Verifier.

Runs a sub-millisecond pure-numpy multi-head classifier on top of the active bi-encoder query
embedding (`<0.2 ms`), escalating ONLY genuinely borderline or polysemous prompts to a compact
INT8 ONNX Zero-Shot NLI verifier (`Xenova/nli-deberta-v3-xsmall`, `~28 ms`).

All heavy dependencies (`numpy`, `onnxruntime`, `tokenizers`) are imported lazily and fail open
cleanly to deterministic routing when absent (e.g. minimal `pyyaml`-only CI environments).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

logger = logging.getLogger("taxonomy.neural_triage")

DEFAULT_NLI_MODEL_ID = "Xenova/nli-deberta-v3-xsmall"
_NLI_MAX_LENGTH = 128

SPEECH_ACT_LABELS: Tuple[str, ...] = (
    "imperative_coding",
    "conceptual_qa",
    "meta_status_or_prompting",
    "casual_world_trivia",
    "read_only_deferral",
)

NEGATED_INTENT_LABELS: Tuple[str, ...] = (
    "testing",
    "review",
    "implement",
    "deploy",
)

_NLI_HYPOTHESES: Tuple[Tuple[str, str], ...] = (
    ("coding", "This is a software engineering, coding agent, technical writing, or product planning task."),
    ("trivia_world", "Everyday personal life, workplace HR, errands, hobbies, social media, movies, food, sports, or medicine."),
    ("deferral", "This asks to only read or inspect without editing code or running tests yet."),
    ("meta_prompt", "This asks to draft a prompt for an AI or check conversation or git status."),
)


def _default_heads_path() -> Path:
    override = os.getenv("TAXONOMY_HEADS_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return Path(__file__).resolve().parent / "data" / "semantic_heads_v2.json"


def _sigmoid(x: float) -> float:
    import math
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class TriagePrediction:
    """Output from neural speech-act classification + optional borderline NLI verification."""

    speech_act: str
    speech_act_probs: Dict[str, float] = field(default_factory=dict)
    p_coding: float = 0.5
    p_imperative: float = 0.5
    negated_intents: FrozenSet[str] = frozenset()
    nli_invoked: bool = False
    nli_scores: Dict[str, float] = field(default_factory=dict)
    should_veto: bool = False
    veto_reason: Optional[str] = None


class NeuralSpeechActClassifier:
    """Compact pure-numpy multi-head linear classifier over L2-normalized bi-encoder query embeddings."""

    def __init__(self, weights_path: Optional[Path] = None):
        self.weights_path = weights_path or _default_heads_path()
        self.loaded: bool = False
        self.embed_model_id: str = ""
        self.dim: int = 0
        self.speech_act_labels: Tuple[str, ...] = SPEECH_ACT_LABELS
        self.neg_labels: Tuple[str, ...] = NEGATED_INTENT_LABELS
        self._W_act: Any = None
        self._b_act: Any = None
        self._temp_act: float = 1.0
        self._w_code: Any = None
        self._b_code: float = 0.0
        self._temp_code: float = 1.0
        self._W_neg: Any = None
        self._b_neg: Any = None
        self._load()

    def _load(self) -> None:
        if not self.weights_path.is_file():
            return
        try:
            import numpy as np  # type: ignore
        except ImportError:
            return
        try:
            raw = json.loads(self.weights_path.read_text(encoding="utf-8"))
            heads = raw.get("neural_heads", {}) if isinstance(raw, dict) else {}
            if not heads:
                return
            self.embed_model_id = str(raw.get("embed_model_id", ""))
            self.dim = int(raw.get("embed_dim", 0))
            sa = heads["speech_act"]
            self.speech_act_labels = tuple(sa["labels"])
            self._W_act = np.asarray(sa["weights"], dtype=np.float32)  # (C, D)
            self._b_act = np.asarray(sa["bias"], dtype=np.float32)     # (C,)
            self._temp_act = max(0.25, float(sa.get("temperature", 1.0)))

            cd = heads["is_coding"]
            self._w_code = np.asarray(cd["weights"], dtype=np.float32)  # (D,)
            self._b_code = float(cd["bias"])
            self._temp_code = max(0.25, float(cd.get("temperature", 1.0)))

            ng = heads["negated_intents"]
            self.neg_labels = tuple(ng["labels"])
            self._W_neg = np.asarray(ng["weights"], dtype=np.float32)   # (K, D)
            self._b_neg = np.asarray(ng["bias"], dtype=np.float32)      # (K,)
            self.loaded = True
        except Exception as exc:
            logger.debug(f"Failed loading neural triage heads from {self.weights_path}: {exc}")
            self.loaded = False

    def predict_from_embedding(
        self,
        query_vec: Any,
        active_embed_model_id: Optional[str] = None,
    ) -> Optional[TriagePrediction]:
        if not self.loaded or query_vec is None:
            return None
        if active_embed_model_id and self.embed_model_id and active_embed_model_id != self.embed_model_id:
            return None
        try:
            import numpy as np  # type: ignore
            q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
            if self.dim and q.shape[0] != self.dim:
                return None

            logits_act = (self._W_act @ q + self._b_act) / self._temp_act
            logits_act = logits_act - float(np.max(logits_act))
            exp_act = np.exp(logits_act)
            probs_act = exp_act / np.maximum(float(np.sum(exp_act)), 1e-12)
            act_map = {
                lbl: round(float(probs_act[idx]), 4)
                for idx, lbl in enumerate(self.speech_act_labels)
            }
            best_idx = int(np.argmax(probs_act))
            best_act = self.speech_act_labels[best_idx]

            logit_code = float((np.dot(self._w_code, q) + self._b_code) / self._temp_code)
            p_code_bin = round(_sigmoid(logit_code), 4)
            p_imperative = round(float(act_map.get("imperative_coding", p_code_bin)), 4)
            p_coding = round(0.45 * p_code_bin + 0.55 * p_imperative, 4)

            logits_neg = self._W_neg @ q + self._b_neg
            pred_negs = frozenset(
                self.neg_labels[i]
                for i in range(len(self.neg_labels))
                if _sigmoid(float(logits_neg[i])) >= 0.72
            )

            return TriagePrediction(
                speech_act=best_act,
                speech_act_probs=act_map,
                p_coding=p_coding,
                p_imperative=p_imperative,
                negated_intents=pred_negs,
                nli_invoked=False,
                nli_scores={},
                should_veto=False,
                veto_reason=None,
            )
        except Exception as exc:
            logger.debug(f"Neural speech-act prediction failed: {exc}")
            return None


class OnnxNliVerifier:
    """Lazy, fail-open INT8 ONNX Zero-Shot NLI verifier for borderline/polysemous prompts."""

    def __init__(self, model_id: str = DEFAULT_NLI_MODEL_ID):
        self.model_id = model_id
        self._lock = threading.Lock()
        self._init_attempted = False
        self._session: Any = None
        self._tokenizer: Any = None
        self._input_names: set[str] = set()
        self._ent_idx: int = 1
        self._con_idx: Optional[int] = 0
        self._np: Any = None
        self._cache: Dict[str, Dict[str, float]] = {}

    def _ensure_loaded(self) -> bool:
        if self._init_attempted:
            return self._session is not None
        with self._lock:
            if self._init_attempted:
                return self._session is not None
            self._init_attempted = True
            try:
                import numpy as np  # type: ignore
                import onnxruntime as ort  # type: ignore
                from tokenizers import Tokenizer  # type: ignore
                from taxonomy.semantic_brain import _find_local_model_dir, _resolve_onnx_model_file
            except ImportError:
                return False

            mdir = _find_local_model_dir(self.model_id)
            if mdir is None:
                return False
            mfile = _resolve_onnx_model_file(mdir)
            tok_file = mdir / "tokenizer.json"
            if mfile is None or not tok_file.is_file():
                return False

            try:
                cfg_file = mdir / "config.json"
                if cfg_file.is_file():
                    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    id2label = {int(k): str(v).lower() for k, v in (cfg.get("id2label") or {}).items()}
                    ent_cand = next((k for k, v in id2label.items() if "entail" in v), None)
                    con_cand = next((k for k, v in id2label.items() if "contradict" in v), None)
                    if ent_cand is not None:
                        self._ent_idx = ent_cand
                    self._con_idx = con_cand

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(6, max(2, os.cpu_count() or 4))
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                try:
                    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                except Exception:
                    pass

                self._session = ort.InferenceSession(
                    str(mfile),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_names = {i.name for i in self._session.get_inputs()}
                tok = Tokenizer.from_file(str(tok_file))
                tok.no_padding()
                tok.enable_truncation(max_length=_NLI_MAX_LENGTH)
                self._tokenizer = tok
                self._np = np
                return True
            except Exception as exc:
                logger.debug(f"NLI verifier init failed ({self.model_id}): {exc}")
                self._session = None
                return False

    def is_available(self) -> bool:
        return self._ensure_loaded()

    def score_hypotheses(self, prompt: str) -> Optional[Dict[str, float]]:
        """Score fixed speech-act hypotheses returning `{key: entailment_minus_contradiction_logit}`."""
        clean = " ".join((prompt or "").strip().split())[:512]
        if not clean:
            return None
        cached = self._cache.get(clean)
        if cached is not None:
            return dict(cached)
        if not self._ensure_loaded():
            return None

        np = self._np
        try:
            pairs = [(clean, hyp) for _, hyp in _NLI_HYPOTHESES]
            encs = self._tokenizer.encode_batch(pairs)
            mlen = min(_NLI_MAX_LENGTH, max(len(e.ids) for e in encs))
            n = len(encs)
            ids = np.zeros((n, mlen), dtype=np.int64)
            mask = np.zeros((n, mlen), dtype=np.int64)
            tids = np.zeros((n, mlen), dtype=np.int64)
            for row, enc in enumerate(encs):
                ln = min(mlen, len(enc.ids))
                ids[row, :ln] = enc.ids[:ln]
                mask[row, :ln] = enc.attention_mask[:ln]
                tids[row, :ln] = enc.type_ids[:ln]

            feeds: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = tids
            logits = self._session.run(None, feeds)[0]

            out: Dict[str, float] = {}
            for row, (key, _) in enumerate(_NLI_HYPOTHESES):
                if self._con_idx is not None and logits.ndim == 2 and logits.shape[1] > max(self._ent_idx, self._con_idx):
                    margin = float(logits[row, self._ent_idx] - logits[row, self._con_idx])
                elif logits.ndim == 2 and logits.shape[1] > self._ent_idx:
                    margin = float(logits[row, self._ent_idx])
                else:
                    margin = 0.0
                out[key] = round(margin, 3)

            if len(self._cache) >= 128:
                self._cache.clear()
            self._cache[clean] = dict(out)
            return out
        except Exception as exc:
            logger.debug(f"NLI inference failed: {exc}")
            return None


class NeuralTriageEngine:
    """Fuses fast query-embedding heads with selective ONNX NLI verification."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        nli_model_id: str = DEFAULT_NLI_MODEL_ID,
        enable_nli: bool = True,
    ):
        self.classifier = NeuralSpeechActClassifier(weights_path=weights_path)
        self.nli = OnnxNliVerifier(model_id=nli_model_id) if enable_nli else None

    def is_ready(self) -> bool:
        return self.classifier.loaded

    def evaluate(
        self,
        prompt: str,
        query_vec: Any,
        gate_reason: str = "",
        active_embed_model_id: Optional[str] = None,
        explicit_override: bool = False,
        force_route: bool = False,
    ) -> Optional[TriagePrediction]:
        base = self.classifier.predict_from_embedding(
            query_vec,
            active_embed_model_id=active_embed_model_id,
        )
        if base is None:
            return None
        if explicit_override or force_route:
            return base

        is_ambiguous_gate = gate_reason.startswith("ambiguous_domain_match") or gate_reason == "default_unmatched"
        max_act_prob = max(base.speech_act_probs.values()) if base.speech_act_probs else 0.5
        non_imperative_top = (
            base.speech_act in ("casual_world_trivia", "conceptual_qa", "meta_status_or_prompting", "read_only_deferral")
        )

        # Very confident non-coding veto without spending NLI milliseconds
        if (base.p_coding <= 0.12 and base.p_imperative <= 0.15) or (
            non_imperative_top and base.p_coding <= 0.22 and max_act_prob >= 0.78 and not gate_reason.startswith("domain_match")
        ):
            return TriagePrediction(
                speech_act=base.speech_act,
                speech_act_probs=base.speech_act_probs,
                p_coding=base.p_coding,
                p_imperative=base.p_imperative,
                negated_intents=base.negated_intents,
                nli_invoked=False,
                nli_scores={},
                should_veto=True,
                veto_reason=f"neural_triage_{base.speech_act}",
            )

        # Check whether prompt is clearly confident engineering without ambiguity
        clearly_coding = (
            not is_ambiguous_gate
            and base.p_coding >= 0.80
            and base.p_imperative >= 0.72
            and max_act_prob >= 0.72
        )
        if clearly_coding:
            return base

        # Borderline / polysemous gate -> escalate to fast ONNX Zero-Shot NLI verifier (~28ms)
        need_nli = (
            is_ambiguous_gate
            or (0.12 < base.p_coding < 0.80)
            or (abs(base.p_coding - base.p_imperative) >= 0.20)
            or (max_act_prob < 0.75)
            or non_imperative_top
        )
        nli_scores = self.nli.score_hypotheses(prompt) if (need_nli and self.nli is not None) else None
        if not nli_scores:
            # Fail safe with calibrated classifier probability alone
            should_veto = bool(non_imperative_top and base.p_coding < 0.38 and max_act_prob >= 0.60)
            return TriagePrediction(
                speech_act=base.speech_act,
                speech_act_probs=base.speech_act_probs,
                p_coding=base.p_coding,
                p_imperative=base.p_imperative,
                negated_intents=base.negated_intents,
                nli_invoked=False,
                nli_scores={},
                should_veto=should_veto,
                veto_reason=f"neural_triage_{base.speech_act}" if should_veto else None,
            )

        ec_code = nli_scores.get("coding", 0.0)
        ec_world = nli_scores.get("trivia_world", 0.0)
        ec_defer = nli_scores.get("deferral", 0.0)
        ec_meta = nli_scores.get("meta_prompt", 0.0)

        # Fuse head probabilities with NLI evidence into calibrated p_coding & p_imperative
        nli_p_code = _sigmoid(0.55 * (ec_code - max(ec_world, ec_meta, -2.0)))
        fused_p_coding = round(max(0.0, min(1.0, (0.55 * base.p_coding) + (0.45 * nli_p_code))), 4)
        fused_p_imp = round(
            max(0.0, min(1.0, (0.60 * base.p_imperative) + (0.40 * (_sigmoid(0.45 * (ec_code - ec_defer)) * nli_p_code)))),
            4,
        )

        veto = False
        veto_reason: Optional[str] = None
        if ec_defer > 1.0 and ec_defer > (ec_code + 0.5) and base.p_imperative < 0.62:
            veto = True
            veto_reason = "neural_nli_read_only_deferral"
        elif ec_meta > 0.8 and ec_meta > (ec_code + 0.5) and base.p_imperative < 0.62:
            veto = True
            veto_reason = "neural_nli_meta_prompt_or_status"
        elif base.speech_act == "imperative_coding":
            # Overrule an imperative_coding prediction via NLI if world trivia beats coding affirmatively
            # or NLI strongly contradicts coding on an ambiguous low-confidence prompt
            if (ec_world > (ec_code + 0.4) and base.p_coding < 0.78) or (
                is_ambiguous_gate and ec_code < -0.95 and base.p_coding < 0.68
            ):
                veto = True
                veto_reason = "neural_nli_casual_world_trivia"
        elif is_ambiguous_gate and (
            (ec_world > ec_code and base.p_coding < 0.82)
            or (fused_p_coding < 0.44 and ec_code < 1.8)
            or (non_imperative_top and base.p_coding < 0.62 and ec_code < 2.2)
        ):
            veto = True
            veto_reason = f"neural_nli_{base.speech_act}"
        elif non_imperative_top and max_act_prob >= 0.55 and fused_p_coding < 0.46 and ec_code < 2.5:
            veto = True
            veto_reason = f"neural_nli_{base.speech_act}"

        return TriagePrediction(
            speech_act=base.speech_act,
            speech_act_probs=base.speech_act_probs,
            p_coding=fused_p_coding,
            p_imperative=fused_p_imp,
            negated_intents=base.negated_intents,
            nli_invoked=True,
            nli_scores=nli_scores,
            should_veto=veto,
            veto_reason=veto_reason,
        )
