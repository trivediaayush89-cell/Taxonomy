"""Universal Automated Multi-Vector Skill Distiller & Pure-Numpy Semantic Auto-Clustering.

Replaces hand-maintained per-skill enrichment dictionaries and static sibling maps with a
general, catalog-agnostic pipeline scaling cleanly from 30 to 2,000+ skills:
1. Cross-catalog boilerplate stripping via paragraph Document Frequency (DF).
2. Deterministic 3-8 positive facet extraction + separate negative contrast boundaries.
3. Average-linkage agglomerative semantic clustering in pure numpy with domain cannot-link
   guardrails for 2-stage hierarchical retrieval and shortlist sibling deduplication.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from taxonomy.models import SkillMetadata
from taxonomy.schema import FRONTMATTER_REGEX, extract_trigger_text

DISTILL_VERSION = "v6"
MAX_POS_FACETS_PER_SKILL = 5
MAX_NEG_FACETS_PER_SKILL = 3
MAX_FACET_CHARS = 420
_MAX_READ_BYTES = 32768

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_HTML_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_HEADING_RE = re.compile(r"^\s*(#{1,4})\s+(.+?)\s*$")
_INLINE_NOT_FOR_RE = re.compile(
    r"(?:(?:^|(?<=[.!?;]\s))(?:\b(?:not\s+for|skip\s+for|skip\s+it\s+for|(?:don'?t|do\s+not|never)\s+use\s+(?:this\s+(?:skill\s+)?)?(?:for|when))\b[^.;!\n]{4,180}[.;]?))",
    re.IGNORECASE,
)
_NEGATIVE_HEADING_RE = re.compile(
    r"\b(?:when\s+not\s+to|not\s+to\s+use|not\s+for|never\s+use\s+this\s+skill|out\s+of\s+scope)\b",
    re.IGNORECASE,
)
_STATIC_BOILERPLATE_HEADING_RE = re.compile(
    r"(?:shared\s+preamble|preamble\s*\(run\s+first\)|askuserquestion|completion\s+status|"
    r"contributor\s+mode|telemetry|browser\s+setup\s*\(aside|browser\s+fallback|"
    r"claims\s+need\s+evidence|capture\s+learnings|gstack\s+review\s+report|"
    r"step\s+0:\s+detect\s+platform|ground\s+rules|done\s+means|^redact$|"
    r"where\s+it\s+lives|^(?:the\s+)?format$|logging\s+a\s+row|^rules$|^scope$|"
    r"before\s+discovery|preregistration|arms\s+and\s+their\s+price|^subagents$)",
    re.IGNORECASE,
)
_CROSS_SKILL_REF_RE = re.compile(
    r"(?:\([^)]*\bskill\s+applies[^)]*\)|\bapply\s+the\s+[a-z0-9_-]+\s+skill\b)",
    re.IGNORECASE,
)
_SHELL_NOISE_LINE_RE = re.compile(
    r"^(?:---|===|\|[-:\s|]+\|$|#!/|export\s+[A-Z0-9_]+=|source\s+|set\s+-[euo]|_BRANCH=|eval\s+)",
    re.IGNORECASE,
)
_VOICE_STOP_WORDS = frozenset({
    "my", "me", "i", "we", "you", "your", "this", "that", "it", "the", "a", "an",
    "too", "many", "why", "how", "what", "which", "who", "should", "stop", "make",
    "open", "show", "call", "tell", "validate", "ask", "asking", "dont", "don't",
    "let", "lets", "ready", "please", "is", "are", "was", "were", "green", "now",
    "gstack", "pstack", "mstack", "astack", "poteto",
})

_CATEGORY_CONCEPT_MAP: Dict[str, str] = {
    "engineering.workflow": "software engineering workflow",
    "architecture.system": "software system architecture, design, and trade-offs",
    "decision.review": "code, security, and technical decision review",
    "verification.qa": "software testing, TDD, verification, and QA",
    "writing.prose": "technical writing, editing, and prose clarity",
    "ui.cleanup": "frontend UI visual cleanup and refactoring",
    "ui.design": "interactive UI visual design and typography",
    "ui.marketing": "marketing landing page design",
    "ui.product": "product web app interface design",
    "ui.polish": "UI interaction polish and detail craft",
    "ui.animation": "web UI animation and spring motion choreography",
    "quality.animation": "UI motion and animation engineering review",
    "frontend.engineering": "production React and frontend web engineering",
    "frontend.react": "React and Next.js performance engineering",
    "ops.performance": "latency profiling and performance debugging",
    "devops.ci": "CI/CD, deployment, release management, and PR queue",
    "mobile.ios": "Swift, SwiftUI, Xcode, and iOS development",
    "mentorship.learning": "codebase walkthrough, mentoring, and guided explanation",
    "research.experiment": "autonomous empirical benchmark and optimization loop",
    "orchestration.lead": "multi-step technical orchestration and planning",
    "engineering.principle": "engineering design principle",
    "engineering.discipline": "focused software change discipline",
    "agy.skills": "Antigravity agent skill creation and discovery",
}

_SINGLE_WORD_HOMONYM_NEG_PROTO = (
    "Everyday non-software conversation, sports games, restaurant food cooking, movies cinema, "
    "historical monuments buildings, hospital emergency medicine, or general unrelated trivia."
)
_UI_DOMAIN_NEG_PROTO = (
    "Pure backend SQL query tuning, database schema design, CLI binary parsing, "
    "or non-UI prose essay rewriting."
)
_PROSE_DOMAIN_NEG_PROTO = (
    "CSS grid visual styling, React JSX layout engineering, spring animation physics, "
    "or database transaction debugging."
)


@dataclass(frozen=True)
class SkillFacet:
    """Single positive or contrastive-negative semantic unit distilled from a skill."""

    polarity: str  # "pos" or "neg"
    kind: str      # "identity", "triggers", "section", "explicit_not_for", "domain_contrast"
    text: str


@dataclass(frozen=True)
class DistilledSkill:
    """Complete multi-facet distilled representation for a single SKILL.md."""

    skill_name: str
    pos_facets: Tuple[SkillFacet, ...]
    neg_facets: Tuple[SkillFacet, ...]
    clean_summary: str
    distill_hash: str


def _normalize_para_digest(text: str) -> Optional[str]:
    norm = " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())
    if len(norm) < 40:
        return None
    return hashlib.sha256(norm[:400].encode("utf-8", errors="ignore")).hexdigest()[:16]


def _read_skill_body(skill: SkillMetadata) -> str:
    if not skill.path:
        return ""
    skill_file = skill.path if skill.path.name == "SKILL.md" else skill.path / "SKILL.md"
    if not skill_file.is_file():
        return ""
    try:
        with skill_file.open("r", encoding="utf-8", errors="ignore") as f:
            raw = f.read(_MAX_READ_BYTES)
    except OSError:
        return ""
    m = FRONTMATTER_REGEX.match(raw)
    return raw[m.end():] if m else raw


def extract_boilerplate_fingerprints(
    skills: Sequence[SkillMetadata],
) -> Tuple[Set[str], Dict[str, str]]:
    """Identify cross-catalog boilerplate paragraph hashes via Document Frequency (DF)."""
    bodies: Dict[str, str] = {}
    df_counts: Counter[str] = Counter()

    for sk in skills:
        if sk.status == "deprecated":
            continue
        raw_body = _read_skill_body(sk)
        if not raw_body:
            continue
        bodies[sk.name] = raw_body
        cleaned = _CODE_FENCE_RE.sub(" ", _HTML_COMMENT_RE.sub(" ", raw_body))
        seen_in_doc: Set[str] = set()
        for block in re.split(r"\r?\n\s*\r?\n", cleaned):
            dig = _normalize_para_digest(block)
            if dig and dig not in seen_in_doc:
                seen_in_doc.add(dig)
                df_counts[dig] += 1

    n_docs = len(bodies)
    if n_docs < 15:
        return set(), bodies
    min_df = max(5, int(0.05 * n_docs)) if n_docs >= 30 else 4
    boilerplate = {dig for dig, cnt in df_counts.items() if cnt >= min_df}
    return boilerplate, bodies


def _clean_line_text(line: str) -> str:
    s = line.strip()
    if not s or _SHELL_NOISE_LINE_RE.match(s):
        return ""
    if s.startswith("<!--"):
        return ""
    # Clean markdown table row pipes cleanly while keeping words
    if s.startswith("|") and s.endswith("|"):
        cells = [c.strip() for c in s.strip("|").split("|") if c.strip() and not set(c.strip()) <= {"-", ":"}]
        s = " - ".join(cells) if cells else ""
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"^[-*•]\s+", "", s)
    return " ".join(s.split())


def _split_clean_sections(
    raw_body: str,
    boilerplate_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Parse raw SKILL.md body into clean positive `(heading, prose)` sections and negative cues."""
    if not raw_body:
        return [], []

    bp = boilerplate_hashes or set()
    cleaned = _CODE_FENCE_RE.sub("\n", _HTML_COMMENT_RE.sub("\n", raw_body))

    sections: List[Tuple[str, str]] = []
    negatives: List[str] = []

    current_heading = ""
    current_lines: List[str] = []
    skip_static = False
    is_neg_sec = False

    def _flush_block(heading: str, lines: List[str], neg_sec: bool, static_skip: bool) -> None:
        if static_skip or not lines:
            return
        # Drop boilerplate paragraphs by DF digest before assembling section prose
        raw_para_buf: List[str] = []
        kept_paras: List[str] = []

        def _commit_para(p_lines: List[str]) -> None:
            joined = " ".join(p_lines).strip()
            if not joined:
                return
            dig = _normalize_para_digest(joined)
            if dig and dig in bp:
                return
            kept_paras.append(joined)

        for ln in lines:
            if not ln.strip():
                _commit_para(raw_para_buf)
                raw_para_buf = []
            else:
                cleaned_ln = _clean_line_text(ln)
                if cleaned_ln:
                    raw_para_buf.append(cleaned_ln)
        _commit_para(raw_para_buf)

        text = " ".join(kept_paras).strip()
        if not text:
            return

        # Extract any inline negative constraints out of positive prose
        if not neg_sec:
            extracted_neg = _INLINE_NOT_FOR_RE.findall(text)
            for en in extracted_neg:
                clean_en = " ".join(en.split()).strip()
                if len(clean_en) >= 12:
                    negatives.append(clean_en)
            text = _INLINE_NOT_FOR_RE.sub(" ", text)
            text = " ".join(text.split()).strip()

        text = _CROSS_SKILL_REF_RE.sub(" ", text)
        text = " ".join(text.split()).strip()
        if len(text) < 20:
            return
        if neg_sec:
            negatives.append(f"{heading}: {text}"[:MAX_FACET_CHARS] if heading else text[:MAX_FACET_CHARS])
        else:
            sections.append((heading, text))

    for line in cleaned.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            _flush_block(current_heading, current_lines, is_neg_sec, skip_static)
            current_heading = re.sub(r"`([^`]+)`", r"\1", hm.group(2)).strip()
            current_lines = []
            skip_static = bool(_STATIC_BOILERPLATE_HEADING_RE.search(current_heading))
            is_neg_sec = bool(_NEGATIVE_HEADING_RE.search(current_heading)) and not skip_static
        else:
            current_lines.append(line)

    _flush_block(current_heading, current_lines, is_neg_sec, skip_static)
    return sections, negatives


def _pack_section_facets(
    readable_name: str,
    sections: Sequence[Tuple[str, str]],
    max_chunks: int = 4,
) -> List[SkillFacet]:
    """Pack diverse section chunks (at most 1 per heading in pass 1 before adding extras)."""
    chunks_per_section: List[List[str]] = []
    for heading, prose in sections:
        h_clean = heading.lstrip("/# ").strip()
        prefix = (
            f"{readable_name} — {h_clean}: "
            if (h_clean and h_clean.lower() not in readable_name.lower())
            else f"{readable_name}: "
        )
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", prose)
        sec_chunks: List[str] = []
        buf = ""
        for sent in sentences:
            s = sent.strip()
            if not s:
                continue
            candidate = f"{buf} {s}".strip() if buf else f"{prefix}{s}"
            if len(candidate) > MAX_FACET_CHARS and buf:
                if len(buf) >= 32:
                    sec_chunks.append(buf[:MAX_FACET_CHARS])
                buf = f"{prefix}{s}"[:MAX_FACET_CHARS]
            else:
                buf = candidate[:MAX_FACET_CHARS]
        if buf and len(buf) >= 32:
            sec_chunks.append(buf[:MAX_FACET_CHARS])
        if sec_chunks:
            chunks_per_section.append(sec_chunks)

    facets: List[SkillFacet] = []
    seen_norms: Set[str] = set()
    round_idx = 0
    while len(facets) < max_chunks:
        added_this_round = False
        for sec_chunks in chunks_per_section:
            if round_idx < len(sec_chunks):
                chunk = sec_chunks[round_idx]
                norm_k = " ".join(chunk.lower().split())[:120]
                if norm_k not in seen_norms:
                    seen_norms.add(norm_k)
                    facets.append(SkillFacet(polarity="pos", kind="section", text=chunk))
                    added_this_round = True
                    if len(facets) >= max_chunks:
                        break
        if not added_this_round:
            break
        round_idx += 1
    return facets


def _extract_capability_facet(readable_name: str, clean_desc: str) -> Optional[SkillFacet]:
    """Split long multi-clause descriptions (>= 110 chars) into one sharp capability facet."""
    if len(clean_desc) < 110:
        return None
    raw_clauses = [
        c.strip(" .;,:-")
        for c in re.split(r"(?:[.;]|\s+—\s+|\s+--\s+)", clean_desc)
        if c.strip(" .;,:-")
    ]
    candidates = [c for c in raw_clauses if len(c) >= 40]
    if len(candidates) < 2 and ", " in clean_desc:
        # Group comma-separated sub-clauses up to a clean 45+ char unit
        grouped: List[str] = []
        buf = ""
        for part in re.split(r",\s+", clean_desc):
            p = part.strip(" .;,:-")
            if not p:
                continue
            cand = f"{buf}, {p}" if buf else p
            if len(cand) >= 45:
                grouped.append(cand)
                buf = ""
            else:
                buf = cand
        if len(buf) >= 40:
            grouped.append(buf)
        candidates = [c for c in grouped if len(c) >= 40]
    if len(candidates) < 2:
        return None

    # Prefer a distinct non-leading capability clause (or longest sharp clause not duplicating full desc)
    norm_full = clean_desc.lower()
    chosen: Optional[str] = None
    for idx_c, clause in enumerate(candidates):
        if idx_c > 0 and clause.lower() != norm_full and len(clause) < int(len(clean_desc) * 0.78):
            if chosen is None or len(clause) > len(chosen):
                chosen = clause
    if chosen is None:
        chosen = max(candidates, key=len)
    if not chosen or chosen.lower() == norm_full:
        return None
    return SkillFacet(
        polarity="pos",
        kind="capability",
        text=f"{readable_name}: {chosen}"[:MAX_FACET_CHARS],
    )


def distill_skill_facets(
    skill: SkillMetadata,
    boilerplate_hashes: Optional[Set[str]] = None,
    raw_body: Optional[str] = None,
) -> DistilledSkill:
    """Distill a SKILL.md into clean multi-vector positive facets + contrastive negative boundaries."""
    base_name = skill.name.split(":", 1)[1] if ":" in skill.name else skill.name
    readable_name = base_name.replace("-", " ").replace("_", " ").strip()
    cat_phrase = _CATEGORY_CONCEPT_MAP.get(skill.category, skill.category.replace(".", " "))

    raw_desc = (skill.description or "").strip()
    inline_neg_from_desc = _INLINE_NOT_FOR_RE.findall(raw_desc)
    clean_desc = _INLINE_NOT_FOR_RE.sub(" ", raw_desc)
    clean_desc = " ".join(clean_desc.split()).strip(" .;")

    # Filter voice-trigger sentences and noisy stop words from concept tags
    good_tags: List[str] = []
    for raw_tag in skill.tags:
        t = raw_tag.strip()
        if not t:
            continue
        parts = [p for p in re.split(r"[-\s_]+", t.lower()) if p]
        if len(parts) <= 2 and not any(p in _VOICE_STOP_WORDS for p in parts):
            good_tags.append(t)
        if len(good_tags) >= 10:
            break

    id_parts = [f"{readable_name} ({cat_phrase}): {clean_desc or raw_desc}."]
    if good_tags:
        id_parts.append("Concepts: " + ", ".join(good_tags) + ".")
    identity_text = " ".join(id_parts).strip()[:MAX_FACET_CHARS]

    pos_facets: List[SkillFacet] = [SkillFacet(polarity="pos", kind="identity", text=identity_text)]
    neg_facets: List[SkillFacet] = []
    seen_neg: Set[str] = set()

    def _add_neg(kind: str, raw_txt: str) -> None:
        clean_n = " ".join(raw_txt.split()).strip()[:MAX_FACET_CHARS]
        norm_n = clean_n.lower()[:120]
        if len(clean_n) >= 16 and norm_n not in seen_neg and len(neg_facets) < MAX_NEG_FACETS_PER_SKILL:
            seen_neg.add(norm_n)
            neg_facets.append(SkillFacet(polarity="neg", kind=kind, text=clean_n))

    for en in inline_neg_from_desc:
        _add_neg("explicit_not_for", en)

    body_text = raw_body if raw_body is not None else _read_skill_body(skill)
    trig = (getattr(skill, "trigger_text", "") or "").strip()
    if not trig and body_text:
        trig = extract_trigger_text(body_text, clean_desc or raw_desc)
    if trig:
        trig_clean = _INLINE_NOT_FOR_RE.sub(" ", trig)
        trig_clean = " ".join(trig_clean.split()).strip()
        if len(trig_clean) >= 24 and trig_clean.lower() not in clean_desc.lower():
            pos_facets.append(
                SkillFacet(
                    polarity="pos",
                    kind="triggers",
                    text=f"{readable_name} usage: {trig_clean}"[:MAX_FACET_CHARS],
                )
            )

    sections, body_negatives = _split_clean_sections(body_text, boilerplate_hashes=boilerplate_hashes)
    for bn in body_negatives:
        _add_neg("explicit_not_for", bn)

    cap_facet = _extract_capability_facet(readable_name, clean_desc or raw_desc)
    if cap_facet is not None and len(pos_facets) < MAX_POS_FACETS_PER_SKILL:
        pos_facets.append(cap_facet)

    remaining_slots = min(2, max(0, MAX_POS_FACETS_PER_SKILL - len(pos_facets)))
    if remaining_slots > 0 and sections:
        sec_facets = _pack_section_facets(readable_name, sections, max_chunks=remaining_slots)
        pos_facets.extend(sec_facets)

    # Structural contrastive negative prototypes (kept strictly separate from positive vectors)
    is_single_word_name = bool(re.fullmatch(r"[a-z]+", base_name.lower()))
    if is_single_word_name:
        _add_neg("domain_contrast", _SINGLE_WORD_HOMONYM_NEG_PROTO)
    if skill.category.startswith(("ui.", "frontend.", "quality.animation")):
        _add_neg("domain_contrast", _UI_DOMAIN_NEG_PROTO)
    elif skill.category == "writing.prose":
        _add_neg("domain_contrast", _PROSE_DOMAIN_NEG_PROTO)

    clean_summary_parts = [identity_text]
    for f in pos_facets[1:3]:
        clean_summary_parts.append(f.text)
    clean_summary = " ".join(clean_summary_parts)[:900]

    sig_payload = "|".join([
        DISTILL_VERSION,
        skill.content_hash or f"{skill.mtime:.2f}",
        *(f"{f.polarity}:{f.kind}:{f.text}" for f in pos_facets),
        *(f"{f.polarity}:{f.kind}:{f.text}" for f in neg_facets),
    ])
    distill_hash = hashlib.sha256(sig_payload.encode("utf-8", errors="ignore")).hexdigest()[:16]

    return DistilledSkill(
        skill_name=skill.name,
        pos_facets=tuple(pos_facets),
        neg_facets=tuple(neg_facets),
        clean_summary=clean_summary,
        distill_hash=distill_hash,
    )


def distill_catalog(skills: Sequence[SkillMetadata]) -> Dict[str, DistilledSkill]:
    """Distill an entire skill catalog with single-pass I/O and DF boilerplate elimination."""
    bp_hashes, bodies = extract_boilerplate_fingerprints(skills)
    out: Dict[str, DistilledSkill] = {}
    for sk in skills:
        if sk.status == "deprecated":
            continue
        out[sk.name] = distill_skill_facets(
            sk,
            boilerplate_hashes=bp_hashes,
            raw_body=bodies.get(sk.name),
        )
    return out


def _domain_family_for_skill(sk: SkillMetadata) -> str:
    cat = (sk.category or "").lower()
    if cat == "writing.prose":
        return "prose"
    if cat.startswith(("ui.", "frontend.", "quality.animation")):
        return "ui"
    if cat == "mobile.ios":
        return "ios"
    if cat == "engineering.principle":
        return "principle"
    return "core"


def compute_semantic_clusters(
    skills: Sequence[SkillMetadata],
    identity_vecs: Sequence[Any],
    merge_threshold: float = 0.76,
    max_cluster_size: int = 10,
) -> Tuple[Dict[str, str], List[str], Any]:
    """Automatic pure-numpy average-linkage semantic clustering over L2-normalized embeddings.

    Works uniformly for N=30..2,500+ skills without hardcoded manual sibling dictionaries, while
    enforcing domain cannot-link separation (e.g. prose editing cannot merge with UI cleanup).

    Returns:
        (skill_to_cluster_id, ordered_cluster_ids, cluster_centroid_matrix)
    """
    import numpy as np  # type: ignore

    n = len(skills)
    if n == 0:
        return {}, [], np.zeros((0, 0), dtype=np.float32)

    names = [s.name for s in skills]
    families = [_domain_family_for_skill(s) for s in skills]
    mat = np.stack([np.asarray(v, dtype=np.float32) for v in identity_vecs], axis=0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-12)

    if n == 1:
        return {names[0]: "cluster_000"}, ["cluster_000"], mat.copy()

    # Exact cosine pair list above merge_threshold, sorted descending
    sim_matrix = mat @ mat.T
    rows, cols = np.where(np.triu(sim_matrix, k=1) >= merge_threshold)
    pairs: List[Tuple[float, int, int]] = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        if families[r] != families[c] and not ({families[r], families[c]} <= {"core"}):
            # Prevent cross-domain merging (e.g. pstack-unslop 'prose' vs unslop 'ui')
            if {families[r], families[c]} & {"prose", "ios", "principle"} or (
                families[r] == "ui" and families[c] == "prose"
            ):
                continue
        pairs.append((float(sim_matrix[r, c]), r, c))
    pairs.sort(key=lambda t: (-t[0], names[t[1]], names[t[2]]))

    parent = list(range(n))
    members: Dict[int, List[int]] = {i: [i] for i in range(n)}
    sum_vecs: Dict[int, Any] = {i: mat[i].copy() for i in range(n)}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _sim, u, v in pairs:
        ru = _find(u)
        rv = _find(v)
        if ru == rv:
            continue
        mu = members[ru]
        mv = members[rv]
        if len(mu) + len(mv) > max_cluster_size:
            continue
        # Verify average linkage cosine between centroids meets merge_threshold
        cu = sum_vecs[ru] / max(float(np.linalg.norm(sum_vecs[ru])), 1e-12)
        cv = sum_vecs[rv] / max(float(np.linalg.norm(sum_vecs[rv])), 1e-12)
        if float(np.dot(cu, cv)) < merge_threshold:
            continue
        if len(mu) < len(mv):
            ru, rv = rv, ru
        parent[rv] = ru
        members[ru].extend(members.pop(rv))
        sum_vecs[ru] = sum_vecs[ru] + sum_vecs.pop(rv)

    # Order clusters deterministically by smallest member name
    groups = sorted(members.values(), key=lambda idxs: min(names[i] for i in idxs))
    skill_to_cluster: Dict[str, str] = {}
    cluster_ids: List[str] = []
    centroids: List[Any] = []

    for cid_num, idxs in enumerate(groups):
        cid = f"cluster_{cid_num:03d}"
        cluster_ids.append(cid)
        centroid = mat[idxs].mean(axis=0)
        centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
        centroids.append(centroid.astype(np.float32))
        for i in idxs:
            skill_to_cluster[names[i]] = cid

    centroid_matrix = np.stack(centroids, axis=0).astype(np.float32)
    return skill_to_cluster, cluster_ids, centroid_matrix
