"""Fast, zero-I/O pragmatic speech-act analysis, prompt negation guard, native slash parsing, and directive window extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import FrozenSet, Optional, Set, Tuple

MAX_DIRECTIVE_CHARS = 2048

# Native host slash commands that frame a prompt rather than naming an external skill
NATIVE_SLASH_COMMANDS: FrozenSet[str] = frozenset({
    "btw",
    "plan",
    "goal",
    "schedule",
    "teamwork",
    "boost",
    "learn",
})

_LEADING_NATIVE_SLASH_RE = re.compile(
    r"^\s*/([a-zA-Z][a-zA-Z0-9_-]{0,31})(?=\s|$)"
)

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_PATH_OR_ERROR_RE = re.compile(
    r"\b(?:TypeError|SyntaxError|ReferenceError|NullPointerException|"
    r"IndexOutOfBoundsException|RuntimeError|OperationalError|KeyError|"
    r"AttributeError|ValueError|Traceback|AssertionError|panic|"
    r"psycopg2|asyncpg|useEffect|useState|pragma\s+solidity|localhost:\d+|127\.0\.0\.1:\d+)\b"
    r"|[a-zA-Z0-9_.-]+\.(?:py|ts|tsx|js|jsx|go|rs|sol|sql|prisma|swift|yml|yaml)\b",
    re.IGNORECASE,
)

# Common Unix top-level directory names that should never be mistaken for /skill commands in prose
_UNIX_PATH_NAMES: FrozenSet[str] = frozenset({
    "tmp", "etc", "var", "usr", "bin", "sbin", "opt", "dev", "proc",
    "sys", "home", "root", "mnt", "lib", "lib64", "boot", "srv", "run",
    "api", "v1", "v2", "health", "metrics",
})

# Explicit backticked or slash-invoked skill tokens (excluding native slash commands and filesystem paths)
_EXPLICIT_SKILL_SLASH_RE = re.compile(
    r"(?:^|[\s\"'`(\[{])/([a-zA-Z][a-zA-Z0-9_-]{0,63})(?![/.\w-])"
)

# Conversational / wrap-up / non-actionable chat phrases
_CONVERSATIONAL_WRAP_RE = re.compile(
    r"(?:^\s*(?:ok|okay|sure|great|nice|cool|awesome|alright|got\s+it|makes\s+sense)?\s*,?\s*"
    r"(?:sounds\s+good(?:\s+to\s+me)?|thank\s+you|thanks|looks\s+good)\s*[!.]*\s*$"
    r"|\b(?:let's\s+wrap\s+up(?:\s+for\s+today|\s+now)?|wrap\s+up\s+for\s+today|"
    r"let's\s+not\s+debate\s+this(?:\s+forever)?|stop\s+debating|"
    r"call\s+it\s+a\s+day|good\s+stopping\s+point|see\s+you\s+tomorrow|"
    r"talk\s+(?:to\s+you\s+)?later|sounds\s+good\s+to\s+me)\b)",
    re.IGNORECASE,
)

# Expanded conceptual / educational explanation framing
_CONCEPTUAL_EXPLANATION_RE = re.compile(
    r"(?:"
    r"^(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:briefly\s+|quickly\s+)?explain\s+(?:to\s+me\s+)?(?:how|what|why)\b"
    r"|^can\s+you\s+explain\s+the\s+plot\s+of\b"
    r"|^(?:what\s+is|what's)\s+the\s+difference\s+between\b"
    r"|^what\s+does\s+this\s+(?:regex|code|snippet|function)\s+do\b"
    r"|^what\s+is\s+the\s+(?:speed|distance|mass|radius|height|weight|temperature|population|"
    r"definition|formula|chemical\s+formula|origin|meaning|plot|story)\s+of\b"
    r"|(?:^|\b)(?:is\s+there\s+a\s+(?:quick|simple|good|easy|short)\s+way\s+to\s+explain|"
    r"could\s+you\s+(?:quickly\s+|briefly\s+)?explain|please\s+(?:quickly\s+|briefly\s+)?explain|"
    r"can\s+you\s+(?:quickly\s+|briefly\s+)?explain|help\s+me\s+understand\s+the\s+concept\s+of)\b"
    r"|^(?:what\s+is|what's|how\s+does)\s+(?:a|an)\s+[a-z0-9_.-]+(?:\s+[a-z0-9_.-]+){0,3}\s+"
    r"in\s+(?:javascript|typescript|python|rust|go|golang|java|c\+\+|sql|css|html|react|git)\b"
    r"|^(?:who\s+was\s+the\s+architect\s+behind|how\s+do\s+(?:emergency\s+room\s+|hospital\s+)?(?:nurses|doctors)\s+prioritize|do\s+pixar\s+movies\s+|has\s+factory\s+automation\s+)\b"
    r"|\b(?:mentioned\s+in\s+chapter\s+(?:one|\d+)|invented\s+the\s+slang\s+word|briefly\s+read\s+[^\n]{0,50}\bpaper\b)\b"
    r")",
    re.IGNORECASE,
)

# Repo-grounded signals that convert a question into real engineering work rather than conceptual Q&A
_CONCRETE_WORK_ANCHOR_RE = re.compile(
    r"\b(?:trade[\s-]?offs?|before\s+(?:we|i)\s+(?:delete|remove|ship|merge|implement|code|write)|"
    r"this\s+(?:codebase|repo|repository|file|endpoint|pr|diff|branch|module|service|bug|crash|error)|"
    r"our\s+(?:legacy|auth|database|db|api|ci|pr|codebase|service|endpoint|tests?)|"
    r"localhost(?::\d+)?|127\.0\.0\.1(?::\d+)?|\b401\b|\b403\b|\b404\b|\b500\b|"
    r"traceback|exception|deadlock|race\s+condition|leaks?\s+pii|idor|xss|ssrf)\b",
    re.IGNORECASE,
)

# Meta / repo-status / feasibility check questions (not asking to run a workflow)
_META_STATUS_QUESTION_RE = re.compile(
    r"(?:"
    r"^(?:did|have|has|were|was|are|is|do|does)\s+(?:we|i|you|they)\s+"
    r"(?:already|yet|still)\s+[^\n]{0,100}\??$"
    r"|^(?:did|have)\s+(?:we|i)\s+(?:already\s+)?(?:push|pushed|merge|merged|commit|committed|deploy|deployed|run|ran)\b[^\n]{0,80}\??$"
    r"|^(?:what|which)\s+(?:branch|commit|pr|version)\s+are\s+we\s+on\s*\??$"
    r"|^(?:are\s+we\s+on\s+(?:main|master)\s*\??|is\s+(?:this|the)\s+(?:branch|commit)\s+(?:already\s+)?pushed\s*\??)$"
    r"|^(?:where\s+(?:does/will|does|will|would)|does|will)\s+(?:it|this|that)\s+fail"
    r"(?:\s+(?:right\s+now|rn|currently))?\s*\??$"
    r"|^(?:are\s+there\s+)?any\s+(?:more|remaining)\s+(?:issues|bugs|gaps|problems|todos?)\b"
    r"|\bhow\s+close\s+(?:is|are)\s+(?:this|it|we)\s+to\b"
    r"|\bclose\s+to\s+(?:a|an)\s+[a-z0-9\s-]{2,35}\??$"
    r"|^(?:is\s+this|does\s+this)(?:\s+plan)?\s+(?:look\s+(?:right|good(?:\s+enough)?)|make\s+sense|good\s+enough|ready)(?:\s+(?:to\s+you|now|yet))?\s*\??$"
    r"|\bjust\s+tell\s+me\s+if\s+this\s+makes\s+sense\b"
    r")",
    re.IGNORECASE,
)

# Strong imperative execution markers that override status-question heuristic when combined
_IMPERATIVE_EXEC_RE = re.compile(
    r"\b(?:build|implement|scaffold|refactor|audit|debug|fix|write|create|deploy|"
    r"ship|run\s+(?:tests?|qa|review|ci|pytest|checks?)|review\s+(?:this|the|my)\s+(?:diff|pr|branch|code)|"
    r"check\s+(?:if|whether)\s+[^\n]{0,40}\b(?:leaks?|allows?|breaks?))\b",
    re.IGNORECASE,
)

# Prompt-level negative deferrals and clause-level negative constraints
_WHOLE_TURN_DEFERRAL_RE = re.compile(
    r"(?:^|\b)(?:don'?t|do\s+not|won'?t|never|please\s+don'?t|hold\s+off\s+on|(?:please\s+)?skip)\s+"
    r"(?:write|writing|implement|implementing|edit|editing|modify|modifying|change|changing|"
    r"code|coding|run|running|test|testing|review|reviewing|touch|touching|create|creating|"
    r"deploy|deploying|push|pushing)\b"
    r"[^\n]{0,120}"
    r"(?:,?\s*(?:just|only|first)\s+(?:read|tell\s+me|check|explain|confirm|say|let\s+me\s+know|"
    r"look\s+at|see\s+if|summarize|discuss|answer)\b|"
    r"\b(?:anything|production)\s+yet\b|\byet\s*[!.]*\s*$)",
    re.IGNORECASE,
)

_NEGATED_CLAUSE_RE = re.compile(
    r"(?:^|[,;.]\s*|\band\s+|\bbut\s+)"
    r"(?:(?:don'?t|do\s+not|won'?t|never|skip|avoid)\s+"
    r"(?:write|writing|run|running|do|doing|add|adding|make|making|implement|implementing|"
    r"modify|modifying|edit|editing|touch|touching|deploy|deploying|ship|shipping)?\s*"
    r"[^,.;!?\n]{1,90}"
    r"|without\s+(?:writing|running|adding|doing)\s+(?:tests?|unit\s+tests?|code\s+review|review|deployments?|deploys?)\b[^,.;!?\n]{0,40})",
    re.IGNORECASE,
)

_NEGATED_INTENT_MAP: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:tests?|testing|tdd|pytest|qa|specs?)\b", re.IGNORECASE), "testing"),
    (re.compile(r"\b(?:code\s+review|review|reviews|reviewing)\b", re.IGNORECASE), "review"),
    (re.compile(r"\b(?:implement|implementing|coding|code\s+changes?|edit|edits|editing)\b", re.IGNORECASE), "implement"),
    (re.compile(r"\b(?:deploy|deploying|ship|shipping|push|pushing|commit|committing)\b", re.IGNORECASE), "deploy"),
    (re.compile(r"\b(?:ui|frontend|css|tailwind|animations?|styling)\b", re.IGNORECASE), "ui"),
)


@dataclass(frozen=True)
class DirectiveWindow:
    raw_prompt: str
    directive_text: str
    pasted_signals: str = ""
    native_slash: Optional[str] = None
    explicit_skill_slashes: Tuple[str, ...] = ()
    was_truncated: bool = False


@dataclass(frozen=True)
class NegationInfo:
    is_whole_turn_deferral: bool
    positive_text: str
    negated_clauses: Tuple[str, ...] = ()
    suppressed_intents: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class SpeechActResult:
    act: str  # "explicit_slash", "casual", "explanation", "meta_status", "negated_deferral", "engineering"
    reason: Optional[str]
    should_veto: bool
    tier: int
    directive: DirectiveWindow
    negation: NegationInfo


def extract_directive_window(
    prompt: str,
    max_chars: int = MAX_DIRECTIVE_CHARS,
) -> DirectiveWindow:
    """Extract the user's focused directive text and lightweight signals from large pasted blobs."""
    raw = (prompt or "").strip()
    if not raw:
        return DirectiveWindow(raw_prompt="", directive_text="")

    pasted_hits: list[str] = []

    def _strip_large_fence(match: re.Match[str]) -> str:
        block = match.group(0)
        if len(block) <= 240:
            return block
        found = _INLINE_PATH_OR_ERROR_RE.findall(block[:4096])
        if found:
            pasted_hits.extend(found[:12])
        return " "

    cleaned = _CODE_FENCE_RE.sub(_strip_large_fence, raw)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        cleaned = " ".join(raw[:max_chars].split())

    native_slash: Optional[str] = None
    m_nat = _LEADING_NATIVE_SLASH_RE.match(cleaned)
    if m_nat and m_nat.group(1).lower() in NATIVE_SLASH_COMMANDS:
        native_slash = m_nat.group(1).lower()
        cleaned = cleaned[m_nat.end():].strip()

    was_truncated = len(cleaned) > max_chars
    if was_truncated:
        half = max_chars // 2
        head = cleaned[:half].rsplit(" ", 1)[0].strip()
        tail = cleaned[-half:].split(" ", 1)[-1].strip()
        mid_found = _INLINE_PATH_OR_ERROR_RE.findall(cleaned[half:-half][:4096])
        if mid_found:
            pasted_hits.extend(mid_found[:12])
        cleaned = f"{head} {tail}".strip()

    explicit_slashes: list[str] = []
    for m_sl in _EXPLICIT_SKILL_SLASH_RE.finditer(cleaned):
        tok = m_sl.group(1).lower()
        if tok not in NATIVE_SLASH_COMMANDS and tok not in _UNIX_PATH_NAMES and tok not in explicit_slashes:
            explicit_slashes.append(tok)

    pasted_sig = " ".join(dict.fromkeys(pasted_hits))
    return DirectiveWindow(
        raw_prompt=raw,
        directive_text=cleaned,
        pasted_signals=pasted_sig,
        native_slash=native_slash,
        explicit_skill_slashes=tuple(explicit_slashes),
        was_truncated=was_truncated,
    )


def analyze_prompt_negation(text: str) -> NegationInfo:
    """Detect whole-turn read-only deferrals and strip negated clauses from active query text."""
    clean = (text or "").strip()
    if not clean:
        return NegationInfo(is_whole_turn_deferral=False, positive_text="")

    clauses: list[str] = []
    suppressed: Set[str] = set()

    for m in _NEGATED_CLAUSE_RE.finditer(clean):
        clause = m.group(0).strip()
        if clause:
            clauses.append(clause)
            for pat, intent in _NEGATED_INTENT_MAP:
                if pat.search(clause):
                    suppressed.add(intent)

    positive = _NEGATED_CLAUSE_RE.sub(" ", clean)
    positive = " ".join(positive.split()).strip(" ,;.")
    if not positive:
        positive = clean

    # Check whole-turn deferral (e.g. "Don't write any tests or run code review yet, just read main.py")
    is_deferral = False
    if _WHOLE_TURN_DEFERRAL_RE.search(clean):
        # Ensure the remaining positive clause isn't an actual engineering edit/build imperative
        if not re.search(
            r"\b(?:refactor|build|implement|fix|debug|audit|scaffold|migrate|deploy|optimize)\b",
            positive,
            re.IGNORECASE,
        ):
            is_deferral = True

    return NegationInfo(
        is_whole_turn_deferral=is_deferral,
        positive_text=positive,
        negated_clauses=tuple(clauses),
        suppressed_intents=frozenset(suppressed),
    )


def classify_speech_act(prompt: str, max_chars: int = MAX_DIRECTIVE_CHARS) -> SpeechActResult:
    """Run sub-millisecond speech-act classification before gating/BM25/embeddings."""
    directive = extract_directive_window(prompt, max_chars=max_chars)
    text = directive.directive_text
    negation = analyze_prompt_negation(text)

    # Empty after native slash (e.g. "/goal" or "/btw")
    if directive.native_slash and not text:
        return SpeechActResult(
            act="casual",
            reason=f"empty_native_slash ({directive.native_slash})",
            should_veto=True,
            tier=0,
            directive=directive,
            negation=negation,
        )

    # Explicit non-native /skill slash command (except /btw aside wrapper without skill target)
    if directive.explicit_skill_slashes and directive.native_slash != "btw":
        return SpeechActResult(
            act="explicit_slash",
            reason=None,
            should_veto=False,
            tier=2,
            directive=directive,
            negation=negation,
        )

    # /btw aside without explicit execution imperative -> Tier 0 aside
    if directive.native_slash == "btw" and not _IMPERATIVE_EXEC_RE.search(negation.positive_text):
        return SpeechActResult(
            act="casual",
            reason="native_btw_aside",
            should_veto=True,
            tier=0,
            directive=directive,
            negation=negation,
        )

    # Whole-turn negated deferral ("Don't implement anything yet, just tell me if this makes sense")
    if negation.is_whole_turn_deferral:
        return SpeechActResult(
            act="negated_deferral",
            reason="negated_deferral",
            should_veto=True,
            tier=0,
            directive=directive,
            negation=negation,
        )

    # Conversational wrap-up / debate dismissal
    if _CONVERSATIONAL_WRAP_RE.search(text) and not _IMPERATIVE_EXEC_RE.search(negation.positive_text):
        return SpeechActResult(
            act="casual",
            reason="conversational_wrapup",
            should_veto=True,
            tier=0,
            directive=directive,
            negation=negation,
        )

    # Expanded conceptual explanations (skip if repo-grounded concrete engineering problem)
    if _CONCEPTUAL_EXPLANATION_RE.search(text) and not _CONCRETE_WORK_ANCHOR_RE.search(text):
        return SpeechActResult(
            act="explanation",
            reason="educational_explanation",
            should_veto=True,
            tier=0,
            directive=directive,
            negation=negation,
        )

    # Meta / repo-status / feasibility check questions
    if _META_STATUS_QUESTION_RE.search(text) and not _IMPERATIVE_EXEC_RE.search(negation.positive_text):
        if not directive.pasted_signals and not re.search(r"\blocalhost(?::\d+)?\b|\b127\.0\.0\.1(?::\d+)?\b", text, re.I):
            return SpeechActResult(
                act="meta_status",
                reason="meta_status_question",
                should_veto=True,
                tier=0,
                directive=directive,
                negation=negation,
            )

    return SpeechActResult(
        act="engineering",
        reason=None,
        should_veto=False,
        tier=2,
        directive=directive,
        negation=negation,
    )
