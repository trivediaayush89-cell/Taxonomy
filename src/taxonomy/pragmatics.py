"""Fast, zero-I/O pragmatic speech-act analysis, prompt negation guard, native slash parsing, and directive window extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import FrozenSet, List, Optional, Set, Tuple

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
    r"|^(?:remind\s+me|what\s+did\s+we\s+(?:decide|agree\s+on)|what\s+decision\s+did\s+we)\b"
    r"|^(?:can\s+you\s+|could\s+you\s+)?check\s+(?:if|whether)\s+[^\n]{0,90}\b(?:is\s+(?:running|listening|alive|up|healthy|finished|done)|has\s+(?:finished|completed|stopped))\b"
    r"|^(?:where\s+(?:does/will|does|will|would)|does|will)\s+(?:it|this|that)\s+fail"
    r"(?:\s+(?:right\s+now|rn|currently))?\s*\??$"
    r"|^(?:are\s+there\s+)?any\s+(?:more|remaining)\s+(?:issues|bugs|gaps|problems|todos?)\b"
    r"|\bhow\s+close\s+(?:is|are)\s+(?:this|it|we)\s+to\b"
    r"|\bclose\s+to\s+(?:a|an)\s+[a-z0-9\s-]{2,35}\??$"
    r"|^(?:is\s+this|does\s+this)(?:\s+plan)?\s+(?:look\s+(?:right|good(?:\s+enough)?)|make\s+sense|good\s+enough|ready)(?:\s+(?:to\s+you|now|yet))?\s*\??$"
    r"|\bjust\s+tell\s+me\s+if\s+this\s+makes\s+sense\b"
    r"|(?:^|\b)(?:give\s+me|write\s+me|draft\s+(?:me\s+)?|craft\s+(?:me\s+)?)\s+(?:a|an)\s+(?:\w+\s+){0,2}prompt\s+"
    r"(?:i\s+can\s+(?:paste|use)|which\s+the\s+(?:main\s+)?agent|that\s+the\s+(?:main\s+)?agent|"
    r"for\s+(?:an?\s+|the\s+)?(?:main\s+)?(?:agent|chat|llm|claude|assistant))\b"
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
    r"(?:(?:^|\b)(?:don'?t|do\s+not|won'?t|never|please\s+don'?t|hold\s+off\s+on|(?:please\s+)?skip)\s+"
    r"(?:write|writing|implement|implementing|edit|editing|modify|modifying|change|changing|"
    r"refactor|refactoring|alter|altering|code|coding|run|running|test|testing|"
    r"review|reviewing|touch|touching|create|creating|deploy|deploying|push|pushing|"
    r"fix|fixing)\b"
    r"[^\n]{0,140}"
    r"(?:,?\s*(?:just|only|first|merely)\s+(?:read|inspect|tell\s+me|check|explain|confirm|say|"
    r"let\s+me\s+know|look\s+at|see\s+if|summarize|discuss|answer|walk\s+(?:me\s+)?through|trace)\b"
    r"|\b(?:anything|production)\s+yet\b|\byet\s*[!.]*\s*$)"
    r"|\bbefore\s+(?:making|doing)\s+any\s+(?:edits?|changes?|modifications?|code\s+changes?)\b"
    r"[^\n]{0,120}\b(?:read|inspect|check|confirm|explain|verify|summarize)\b)",
    re.IGNORECASE,
)

_NEGATED_CLAUSE_RE = re.compile(
    r"(?:(?:^|[,;.]\s*|\band\s+|\bbut\s+)"
    r"(?:please\s+)?(?:don'?t|do\s+not|won'?t|never|skip|avoid)\s+"
    r"(?:write|writing|run|running|do|doing|add|adding|make|making|implement|implementing|"
    r"modify|modifying|edit|editing|refactor|refactoring|alter|altering|touch|touching|deploy|deploying|ship|shipping)?\s*"
    r"[^,.;!?\n]{1,100}"
    r"|\bwithout\s+[a-z]+ing\b[^,.;!?\n]{0,110})",
    re.IGNORECASE,
)

_NEGATED_INTENT_MAP: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:tests?|testing|tdd|pytest|qa|specs?)\b", re.IGNORECASE), "testing"),
    (re.compile(r"\b(?:code[\s-]+review|review|reviews|reviewing)\b", re.IGNORECASE), "review"),
    (re.compile(r"\b(?:implement|implementing|coding|code\s+changes?|edit|edits|editing)\b", re.IGNORECASE), "implement"),
    (re.compile(r"\b(?:deploy|deploying|ship|shipping|push|pushing|commit|committing|prs?|pull\s+requests?)\b", re.IGNORECASE), "deploy"),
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


_LOG_RUN_LINE_RE = re.compile(
    r"^\s*(?:DEBUG|INFO|WARN(?:ING)?|ERROR|TRACE|FATAL|\[\d{4}-|\d{4}-\d{2}-\d{2}[T\s]|"
    r"at\s+\S+\(|File\s+\"[^\"]+\",\s+line\s+\d+)",
    re.IGNORECASE,
)


def _collapse_log_runs(text: str, pasted_hits: list[str]) -> str:
    """Drop multi-line (>= 4 consecutive) log/traceback dumps while keeping signal tokens."""
    lines = text.splitlines()
    if len(lines) < 6:
        return text
    kept: list[str] = []
    run: list[str] = []

    def _flush_run() -> None:
        if len(run) >= 4:
            snippet = "\n".join(run[:40])[:4096]
            found = _INLINE_PATH_OR_ERROR_RE.findall(snippet)
            if found:
                pasted_hits.extend(found[:12])
        else:
            kept.extend(run)
        run.clear()

    for ln in lines:
        if _LOG_RUN_LINE_RE.match(ln):
            run.append(ln)
        else:
            _flush_run()
            kept.append(ln)
    _flush_run()
    return "\n".join(kept)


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
    cleaned = _collapse_log_runs(cleaned, pasted_hits)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        cleaned = " ".join(raw[:max_chars].split())

    native_slash: Optional[str] = None
    m_nat = _LEADING_NATIVE_SLASH_RE.match(cleaned)
    if m_nat and m_nat.group(1).lower() in NATIVE_SLASH_COMMANDS:
        native_slash = m_nat.group(1).lower()
        cleaned = cleaned[m_nat.end():].strip()

    raw_collapsed_len = len(" ".join(raw.split()))
    was_truncated = (len(cleaned) > max_chars) or (len(raw) > max_chars and len(cleaned) < raw_collapsed_len)
    if len(cleaned) > max_chars:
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


_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\s*;\s*|\s*,\s*(?:and\s+then|and|then)\s+"
    r"|\s*,\s+(?=(?:then\s+)?(?:debug|fix|investigate|trace|diagnose|troubleshoot|write|add|create|build|implement|scaffold|refactor|optimize|design|compare|test|verify|run|review|audit|check|draft|open|ship|deploy|document|summarize|polish|clean|strip|remove|convert|export|rebase|migrate|port|model|animate|prepare|grill)\b)"
    r"|\s+(?:and\s+then|and\s+also|then)\s+|\s+\band\b\s+|(?:^|\n)\s*(?:\d+\.|[-*])\s+)"
)
_CLAUSE_ACTION_VERB_RE = re.compile(
    r"\b(?:debug|fix|investigate|trace|diagnose|troubleshoot|write|add|create|build|"
    r"implement|scaffold|refactor|optimize|design|compare|test|verify|run|review|audit|"
    r"check|draft|open|ship|deploy|document|summarize|polish|clean|strip|remove|convert|"
    r"export|rebase|migrate|port|model|animate)\b",
    re.IGNORECASE,
)


def decompose_intent_clauses(text: str, max_clauses: int = 4) -> List[str]:
    """Split a compound multi-task prompt into distinct engineering sub-clauses.

    Returns an empty list for single-intent prompts (including conjunctions over nouns
    such as 'React and Tailwind' or 'SQL injection, XSS, and leaked secrets').
    """
    clean = " ".join((text or "").strip().split())
    if not clean or len(clean) < 20:
        return []
    parts = [p.strip(" ,;.") for p in _CLAUSE_SPLIT_RE.split(clean) if p and p.strip(" ,;.")]
    if len(parts) < 2:
        return []
    valid: List[str] = []
    seen = set()
    for part in parts:
        words = [w for w in re.findall(r"[a-z0-9_.-]+", part.lower()) if len(w) >= 2]
        if len(words) < 2 or len(part) < 10:
            continue
        if not _CLAUSE_ACTION_VERB_RE.search(part):
            continue
        norm = part.lower()
        if norm not in seen:
            seen.add(norm)
            valid.append(part)
    if len(valid) < 2:
        return []
    return valid[:max(2, int(max_clauses))]
