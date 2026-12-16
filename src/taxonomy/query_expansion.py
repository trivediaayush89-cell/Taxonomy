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
            r"|\bcontext\s+window\s+(?:is\s+)?(?:full|limit|running\s+out)\b",
            re.IGNORECASE,
        ),
        ("handoff", "session-handoff", "session", "compact", "continue", "fresh", "agent"),
    ),
    # Downstream breaking-change / impact analysis
    (
        re.compile(
            r"\b(?:break\s+(?:downstream|callers?|other\s+services?)"
            r"|downstream\s+(?:services?|callers?|impact|breakage)"
            r"|schema\s+(?:change|migration)[^.!?\n]{0,40}\bbreak\b"
            r"|what\s+(?:could|might|will)\s+(?:this|that)\s+break"
            r"|ripple\s+effect|impact\s+analysis)\b",
            re.IGNORECASE,
        ),
        ("blast-radius", "blast", "radius", "break", "callers", "diff", "ships"),
    ),
    # Concise prose / de-fluffing
    (
        re.compile(
            r"\b(?:marketing\s+fluff|wordy\s+filler|verbose\s+prose|wordy"
            r"|tighten\s+(?:the\s+)?(?:prose|copy|writing)"
            r"|(?:cut|remove|strip)\s+(?:the\s+)?(?:marketing\s+)?fluff"
            r"|fluffy?\s+(?:copy|prose|writing|text))\b",
            re.IGNORECASE,
        ),
        ("no-prose", "prose", "concise", "writing", "editing", "prune", "unstructured"),
    ),
    # Catch-up / what-changed recap
    (
        re.compile(
            r"\b(?:catch\s+(?:me\s+)?up|bring\s+me\s+up\s+to\s+speed"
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
            r"\b(?:state\s+machine|state\s+model|throwaway\s+prototype|quick\s+poc)\b",
            re.IGNORECASE,
        ),
        ("prototype", "state", "model", "throwaway"),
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
