"""Query-time developer concept and idiom expansion for lexical-semantic bridging."""

from __future__ import annotations

import re
from typing import Callable, Set, Tuple

MAX_EXPANSION_CHARS = 2048

# Pure developer domain concepts mapping idiomatic phrasings -> canonical technical tokens.
# Intentionally avoids pack-prefixed names so any catalog/pack benefits uniformly.
DEV_IDIOM_EXPANSIONS: Tuple[Tuple[re.Pattern[str], Tuple[str, ...]], ...] = (
    # Session handoff / context compaction
    (
        re.compile(
            r"(?:^|[\s\"'`(\[{])/compact(?![/.\w-])"
            r"|\b(?:brand\s+new|fresh|new)\s+(?:chat|session|conversation|thread)\b"
            r"|\bcompact\s+(?:this|the)\s+(?:chat|session|conversation)\b"
            r"|\bcontext\s+window\s+(?:is\s+)?(?:full|limit|running\s+out)\b"
            r"|\b(?:hand\s+(?:this\s+)?over\s+to\s+(?:my|a|the)\s+(?:coworker|teammate|colleague|agent|dev)"
            r"|pick\s+up\s+where\s+we\s+left\s+off|summarize\s+where\s+we\s+left\s+off)\b",
            re.IGNORECASE,
        ),
        ("handoff", "session-handoff", "session", "compact", "continue", "fresh", "agent"),
    ),
    # Downstream breaking-change / impact analysis
    (
        re.compile(
            r"\b(?:break\s+(?:downstream|callers?|other\s+services?)"
            r"|downstream\s+(?:services?|callers?|impact|breakage)"
            r"|schema\s+(?:change|migration)[^.!?\n]{0,40}\b(?:break|explode)\b"
            r"|what\s+(?:else\s+)?(?:could|might|will|would)\s+(?:this|that)\s+(?:break|explode|blow\s+up)"
            r"|(?:refactor|migration|schema|change|deploy|api)\b[^.!?\n]{0,40}\b(?:explode|break\s+downstream)\b"
            r"|ripple\s+effect|impact\s+analysis)\b",
            re.IGNORECASE,
        ),
        ("blast-radius", "blast", "radius", "break", "callers", "diff", "ships"),
    ),
    # Concise prose / de-fluffing / de-AI writing
    (
        re.compile(
            r"\b(?:marketing\s+fluff|wordy\s+filler|verbose\s+prose|wordy"
            r"|(?:tighten|tighter)\s+(?:up\s+)?(?:the\s+)?(?:prose|copy|writing|text|draft)"
            r"|(?:cut|remove|strip)\s+(?:the\s+)?(?:marketing\s+)?fluff"
            r"|fluffy?\s+(?:copy|prose|writing|text)"
            r"|sound(?:s|ing)?\s+like\s+(?:chatgpt|gpt|ai|an?\s+llm|a\s+robot)"
            r"|ai\s+tells|de-?ai)\b",
            re.IGNORECASE,
        ),
        ("pstack-unslop", "no-prose", "prose", "concise", "writing", "editing", "prune", "human"),
    ),
    # Catch-up / what-changed recap
    (
        re.compile(
            r"\b(?:catch\s+(?:me\s+)?up|bring\s+me\s+up\s+to\s+speed"
            r"|fill\s+me\s+in\s+(?:on\s+)?what\s+(?:changed|happened)"
            r"|fill\s+me\s+in\b[^.!?\n]{0,40}\b(?:repo|branch|commit|commits|code|project|pr|since|changed|yesterday|waiting|sprint)\b"
            r"|what\s+changed\s+(?:in\s+this|since|recently)"
            r"|recap\s+(?:what|recent)\s+changed?)\b",
            re.IGNORECASE,
        ),
        ("ketchup", "retro", "catch", "changed", "waiting", "chat", "recap", "summary"),
    ),
    # Redundant / noisy code comments
    (
        re.compile(
            r"\b(?:redundant|obvious|unnecessary|noisy|inline)\s+comments?\b"
            r"|\b(?:strip|remove|delete|clean\s*up)\s+(?:out\s+)?(?:\w+\s+){0,3}comments?\b",
            re.IGNORECASE,
        ),
        ("no-comments", "comment", "comments"),
    ),
    # PRD / product requirements
    (
        re.compile(r"\b(?:prd|product\s+requirements?(?:\s+doc(?:ument)?)?)\b", re.IGNORECASE),
        ("spec", "specification", "plan", "tickets"),
    ),
    # Plan pressure-testing / Socratic interview
    (
        re.compile(
            r"\b(?:interview\s+me|poke\s+holes|pressure[\s-]test"
            r"|stress[\s-]test\s+(?:my|this)\s+(?:plan|idea|design))\b",
            re.IGNORECASE,
        ),
        ("grill-me", "grill", "interview", "socratic", "office-hours", "plan"),
    ),
    # Root-cause / intermittent bug diagnosis
    (
        re.compile(
            r"\b(?:root[\s-]cause|intermittent\s+(?:bug|error|crash|failure)"
            r"|reproduce\s+(?:this|the)\s+(?:bug|crash))\b",
            re.IGNORECASE,
        ),
        ("diagnose", "root", "cause", "regression", "debug"),
    ),
    # SwiftUI / Xcode / iOS simulator
    (
        re.compile(
            r"\b(?:swiftui|uikit|xcode|ios\s+simulator|iphone\s+app|ipad\s+app)\b",
            re.IGNORECASE,
        ),
        ("ios", "swift", "mobile", "iphone"),
    ),
    # Markdown-to-PDF formatting
    (
        re.compile(
            r"\b(?:markdown|md)\b[^.!?\n]{0,40}\b(?:pdf|report|document)\b"
            r"|\bformatted\s+pdf\b",
            re.IGNORECASE,
        ),
        ("pdf", "markdown", "export", "document"),
    ),
    # State machine / throwaway prototype
    (
        re.compile(
            r"\b(?:state\s+machine|state\s+model|throwaway\s+(?:prototype|mockup|ui|app|demo|version)|quick\s+poc)\b",
            re.IGNORECASE,
        ),
        ("prototype", "state", "model", "throwaway"),
    ),
    # Security vulnerability / PII / IDOR / SSRF / XSS review
    (
        re.compile(
            r"\b(?:pii|idor|ssrf|xss|csrf|sqli|sql\s+injection|auth\s+bypass|privilege\s+escalation|leaks?\s+pii)\b",
            re.IGNORECASE,
        ),
        ("security", "audit", "owasp", "review", "vulnerability", "injection", "authorization"),
    ),
    # Architecture decision / trade-off comparison (ADR / database / stack choice)
    (
        re.compile(
            r"\b(?:choose|choosing|pick|picking|deciding)\s+between\s+[\w.+-]+(?:\s+[\w.+-]+)?\s+and\s+[\w.+-]+\b[^.!?\n]{0,60}\b(?:architecture|stack|db|database|framework|backend|service|postgres|sqlite|mysql|redis|mongo|kafka|queue|orm|api|auth)\b"
            r"|\bshould\s+we\s+(?:use|pick|choose|go\s+with)\s+[\w.+-]+\s+or\s+[\w.+-]+\b[^.!?\n]{0,70}\b(?:architecture|stack|db|database|caching|cache|session|storage|messaging|streaming|queue|broker|backend|service|app|multi[\s-]region|cloud|deployment|api|auth|search)\b"
            r"|\b(?:compare|trade-?offs?|pros?\s+and\s+cons)\b[^.!?\n]{0,50}\b(?:architecture|database|sqlite|postgres|framework|approach|design|adr)\b",
            re.IGNORECASE,
        ),
        ("architecture", "adr", "domain", "modeling", "tradeoff", "decision", "design"),
    ),
    # Weekly shipped retro
    (
        re.compile(
            r"\b(?:weekly\s+(?:summary|recap|retro)|what\s+(?:our|the)\s+team\s+shipped)\b",
            re.IGNORECASE,
        ),
        ("retro", "retrospective", "shipped", "weekly"),
    ),
    # Release docs / post-ship documentation
    (
        re.compile(
            r"\b(?:release\s+notes|post[\s-]ship\s+docs|update\s+(?:our\s+)?docs\s+after\s+shipping)\b",
            re.IGNORECASE,
        ),
        ("release", "changelog", "docs", "document"),
    ),
    # Pull request description
    (
        re.compile(
            r"\b(?:pull\s+request\s+description|pr\s+description|pr\s+summary)\b",
            re.IGNORECASE,
        ),
        ("pr", "pull-request", "description"),
    ),
    # Dead code / vibecoded UI cleanup
    (
        re.compile(
            r"\b(?:dead\s+code|unused\s+code|clean\s+up\s+ai\s+slop|vibecoded)\b",
            re.IGNORECASE,
        ),
        ("unslop", "cleanup", "slop"),
    ),
    # Unit / integration / regression test authoring
    (
        re.compile(
            r"\b(?:unit|integration|regression)\s+tests?\b"
            r"|\b(?:write|add)\s+(?:[a-z]+\s+){0,2}tests?\b",
            re.IGNORECASE,
        ),
        ("tdd", "testing", "test-first"),
    ),
)


def expand_dev_query(
    lower_prompt: str,
    prompt_words: Set[str],
    prompt_stems: Set[str],
    stemmer: Callable[[str], str],
) -> Tuple[Set[str], Set[str]]:
    """Expand idiomatic developer prompts with novel concept words and stems."""
    capped = lower_prompt[:MAX_EXPANSION_CHARS] if len(lower_prompt) > MAX_EXPANSION_CHARS else lower_prompt
    extra_words: Set[str] = set()
    extra_stems: Set[str] = set()

    for pat, concept_terms in DEV_IDIOM_EXPANSIONS:
        if pat.search(capped):
            for raw_term in concept_terms:
                term = raw_term.lower().strip()
                if not term:
                    continue
                if term not in prompt_words:
                    extra_words.add(term)
                for part in re.split(r"[-\s]+", term):
                    if len(part) >= 2:
                        if part not in prompt_words:
                            extra_words.add(part)
                        stemmed = stemmer(part)
                        if len(stemmed) >= 2 and stemmed not in prompt_stems:
                            extra_stems.add(stemmed)

    return extra_words, extra_stems
