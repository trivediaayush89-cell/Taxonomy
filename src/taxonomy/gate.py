"""Deterministic Compound Gate for rapid (<1ms) prompt triage (ISS-11, ISS-12, ISS-13)."""

import re
import time
from typing import Any, Optional, Set

from taxonomy.models import GateResult
from taxonomy.pragmatics import MAX_DIRECTIVE_CHARS, classify_speech_act

# Maximum prompt length evaluated to guarantee sub-millisecond execution and ReDoS immunity
MAX_PROMPT_CHARS = MAX_DIRECTIVE_CHARS

# Conversational / trivial prompts to bypass immediately (Tier 0)
CASUAL_EXACT_MATCHES = frozenset({
    "hi", "hello", "hey", "good morning", "good evening", "good afternoon",
    "thanks", "thank you", "thx", "ok", "okay", "yes", "no", "proceed",
    "nevermind", "got it", "cool", "bye", "see ya"
})

CASUAL_PREFIXES = (
    "hey ", "hello ", "hi ", "thanks", "thank you", "what time is it",
    "what is the capital", "can you recommend a good book", "nevermind",
    "yes, please", "yes please", "sure, go ahead", "goodbye", "bye ",
)

# Metaphoric or casual phrases that contain engineering words but should NOT trigger heavy routing (Tier 0)
CASUAL_METAPHOR_PATTERNS = [
    re.compile(
        r"\b(?:build|scaffold|implement|create|design|make|plan) (?:a|an) (?:\w+ ){0,5}"
        r"(?:habit|analogy|metaphor|relationship|bridge|sandwich|poem|song|story|joke|pun|prank|meme|"
        r"grocery list|birthday card|recipe|workout|film|movie|wall|dinner|party|vacation)\b",
        re.I,
    ),
    re.compile(r"\b(?:what is|favorite) feature\b", re.I),
]

# Explanation / learning patterns (Tier 0 - educational, bypass multi-tool routing)
EXPLANATION_PATTERNS = [
    re.compile(r"^(?:can you )?explain (?:how|what|why)\b", re.I),
    re.compile(r"^can you explain the plot of\b", re.I),
    re.compile(r"^what is the difference between\b", re.I),
    re.compile(r"^what does this (?:regex|code|snippet|function) do\b", re.I),
    re.compile(r"^what is the (?:speed|distance|mass|radius|height|weight|temperature|population|definition|formula|chemical formula|origin|meaning|plot|story) of\b", re.I),
]

# Micro-fix patterns (Tier 1 - single-line typo, rename, console.log, quick-fix)
MICRO_FIX_PATTERNS = [
    re.compile(r"^fix (?:the )?typo\b", re.I),
    re.compile(r"^rename (?:the )?variable\b", re.I),
    re.compile(r"^add a console\.log\b", re.I),
    re.compile(r"^change the background color in [^\n]+ to #[0-9a-fA-F]+\b", re.I),
    re.compile(r"^quick(?: |-)?fix\b", re.I),
    re.compile(r"^one(?: |-)?line(?: |-)?fix\b", re.I),
    re.compile(r"^update (?:the )?import\b", re.I),
    re.compile(r"^bump (?:the )?version\b", re.I),
]

# Recognized 2-letter technical tokens (ISS-12)
TECH_2LETTER_TOKENS = frozenset({
    "ui", "ux", "db", "ci", "cd", "qa", "go", "ai", "js", "ts", "ip", "os", "io", "pr", "k8s"
})

# Explicit Engineering & Domain Triggers (Tier 2/3)
DOMAIN_PATTERNS = [
    # Auth & API & Backend
    re.compile(r"\b(?:jwt|authentication|auth|refresh token|oauth|login page|password hashing|endpoint|backend|rest api|graphql|grpc)\b", re.I),
    # Smart Contract & Security
    re.compile(r"\b(?:smart contract|smart-contract|erc-20|erc-721|erc-1155|solidity|reentrancy|defi|flash loan|evm|foundry|hardhat|ethers|ethers\.js|web3\.js|oracle\s+manipulation|lending\s+pool|liquidation\s+contract)\b", re.I),
    re.compile(r"\b(?:(?:security|smart[\s-]contract|ci|code|accessibility|devex|test)\s+audit|audit\s+(?:this|our|the)\s+(?:contract|code|ci|repo|workflow|security|prose|agent|ui|animations?))\b", re.I),
    # QA, Testing, Quality Gate
    re.compile(r"\b(?:pytest|integration tests?|e2e tests?|quality gate|lint and typecheck|ci pipeline|test suite|verification|pyright|mypy|static analysis|typecheck|type-check)\b", re.I),
    # Database, SQL & Storage
    re.compile(r"\b(?:postgresql|postgres|mysql|sqlite|prisma|supabase|sql queries|database query|database schema|redis|cte|common table expression|subquery|database\b[^.!?\n]{0,30}\b(?:choking|spike|overload|stalling|deadlock|bottleneck))\b", re.I),
    # Security, Vulnerability & CVEs
    re.compile(r"\b(?:cve|vulnerabilit(?:y|ies)|secret leaks?|owasp|semgrep|snyk|security scan|security scanner|token vault|pii|idor|ssrf|xss)\b", re.I),
    # Exceptions & Stack Traces (Bugs / Crashes)
    re.compile(r"\b(?:exception|traceback|syntaxerror|typeerror|referenceerror|nullpointerexception|indexoutofboundsexception|runtimeerror|panic)\b", re.I),
    # Performance & Concurrency & React/Next.js Optimization
    re.compile(r"\b(?:memory leak|p99|latency|load testing|profiling|thread pool|concurrency|websocket cluster)\b", re.I),
    re.compile(r"\b(?:react|nextjs|next\.js|ssr|rsc|suspense|waterfall|bundle size|rerender|hydration)\b", re.I),
    # UI / Design Engineering / Marketing / Product / Cleanup / Animation
    re.compile(r"\b(?:website|webpage|landing page|landing-page|marketing\s+(?:site|website|page|landing|copy|fluff|button|hero)|portfolio|showcase|one-pager|hero section|scrollytelling)\b", re.I),
    re.compile(r"\b(?:navbar|hamburger menu|tailwind|wcag|accessible|accessibility|dark-mode|design system|design tokens|micro-interactions)\b", re.I),
    re.compile(r"\b(?:whiteboard canvas|fluid animations|visual styling|widget|interactive html|generative ui|card-widget|font pairings)\b", re.I),
    re.compile(r"\b(?:dashboard|saas\s+(?:dashboard|app|ui|interface|application|settings|landing)|admin settings|web-app|web app|onboarding|product-ui|documentation\s+(?:site|website|page|pages|generator)|api documentation|blog\s+(?:post|layout|site|website|template|writing|prose))\b", re.I),
    re.compile(r"\b(?:vibecoded|vibe-coded|ai-slop|generic-ui|restyle|redesign|isolated-component|single-component|(?:throwaway|ui|state(?:\s+machine)?|clickable|interactive|fast)\s+prototype)\b", re.I),
    re.compile(r"\b(?:framer-motion|prefers-reduced-motion|(?:ui|page|css|keyframe|smooth)\s+transitions?|transition\s+choreography|(?:ui|spring|fluid)\s+motion|motion\s+design|easing|spring\s+(?:physics|animations?|motion|choreography|boot|framework)|cubic-bezier)\b", re.I),
    # Architecture & Orchestration & GitHub OSS
    re.compile(r"\b(?:microservice|microservices|scaffold|refactor|monolith|monolithic|architecture|architectural|full-stack|system\s+design)\b", re.I),
    re.compile(r"\b(?:courtroom|jury|adversarial|verdict|cross-examination)\b", re.I),
    re.compile(r"\b(?:github|pull request|pull-request|triage\s+(?:issues?|prs?|bugs?|tickets?)|(?:github|jira|linear)\s+issues?|issue\s+tracker)\b", re.I),
    # Platform, Automation, Plugins & Customization
    re.compile(r"\b(?:cron|scheduled task|recurring task|cron job)\b", re.I),
    re.compile(r"\b(?:install plugin|marketplace plugin|mcp server|customization|skill-creator|find-skills)\b", re.I),
    # CLI, Systems, Parsers, Compilers & Pipelines (ISS-12)
    re.compile(r"\b(?:cli|parser|lexer|compiler|interpreter|sdk|daemon|middleware|pipeline|worker|queue|subprocess|threading|multiprocessing|(?:background|worker)\s+jobs?)\b", re.I),
    # Languages, Runtimes & Cloud (ISS-12)
    re.compile(r"\b(?:python|rust|golang|typescript|javascript|nodejs|node\.js|fastapi|flask|django|express|actix|tokio|spring\s+boot|docker|kubernetes|k8s|terraform|ansible)\b", re.I),
    # VCS & CI/CD (ISS-12)
    re.compile(r"\b(?:git|pull-request|(?:git|feature|main|master|release)\s+branch|branch\s+(?:diff|changes?|merge|rebase)|git\s+commit|commit\s+(?:history|message|diff|changes?)|rebase|ci/cd|github actions|(?:agent|ci|engineering|github|release|tdd|deploy)\s+workflows?)\b", re.I),
    # Stack & Engineering Workflow Triggers (gstack, astack, pstack, mstack)
    re.compile(
        r"\b(?:gstack|pstack|mstack|astack|poteto|poteto-mode|karpathy|autoresearch|"
        r"grill-me|grill me|office-hours|office hours|test-driven|domain modeling|"
        r"blast radius|code review|pre-landing|"
        r"(?:team|weekly|sprint|coding)\s+retro|retrospective|diagnose\s+(?:this|the|a)?\s*(?:bug|crash|error|failure|deadlock|leak|regression|latency)|ship pr|ship this|gstack-ship)\b",
        re.I,
    ),
    # Explicit leading/inline /skill invocation (excluding native commands & paths) and natural-language pool triggers
    re.compile(
        r"(?:^|[\s\"'`(\[{])/(?!(?:btw|plan|goal|schedule|teamwork|boost|learn|tmp|etc|var|usr|bin|sbin|opt|dev|proc|sys|home|root|mnt|lib|api)\b)[a-zA-Z][a-zA-Z0-9_-]{1,63}(?![/.\w-])"
        r"|\blocalhost(?::\d+)?\b|\b127\.0\.0\.1(?::\d+)?\b"
        r"|\bpdf\s+(?:report|document|file|export|generation|template)\b"
        r"|\b(?:make|create|generate|build|export|render|save|turn|convert)\b[^.!?\n]{0,30}\bpdf\b"
        r"|\b(?:release\s+docs?|docs?\s+after\s+shipping|document\s+(?:this\s+)?release|changelog|ship(?:ping|ped)\s+(?:this\s+)?release)\b"
        r"|\b(?:what\s+(?:we|our\s+team|the\s+team)\s+shipped|team\s+shipped|shipped\s+(?:this\s+week|last\s+week|recently))\b"
        r"|\b(?:before\s+(?:i\s+start\s+|we\s+start\s+)?coding|before\s+(?:writing|i\s+write|we\s+write)\s+(?:any\s+)?code|before\s+implementing)\b"
        r"|\b(?:hand[\s-]+off|another\s+agent\s+can\s+continue|(?:next|fresh)\s+(?:agent|session)\s+(?:can|to)\s+continue|"
        r"compact\s+(?:this|the)\s+(?:chat|session|conversation)\s+so\b|"
        r"summarize\s+(?:this\s+)?(?:chat|session|conversation)\s+(?:for|so)\s+(?:another|the\s+next)\s+agent)\b",
        re.I,
    ),
]

# Bare polysemous words shared with non-coding domains (marked ambiguous for Neural Triage / NLI)
_AMBIGUOUS_DOMAIN_PATTERN = re.compile(
    r"\b(?:unslop|slop|animate|animations?|automation|wayfinder|handoff|statechart|tdd)\b",
    re.I,
)

# Single pre-compiled alternation matching DOMAIN_PATTERNS in one pass (keeps 2048-char gating sub-millisecond)
_COMBINED_DOMAIN_PATTERN = re.compile(
    "|".join(f"(?:{p.pattern})" for p in DOMAIN_PATTERNS),
    re.I,
)

# Unambiguous engineering action verbs that signify technical work standalone
STRONG_ENGINEERING_VERBS = frozenset({
    "scaffold", "refactor", "architect", "audit", "optimize", "profile",
    "automate", "containerize", "provision", "benchmark", "triage",
})

AMBIGUOUS_ENGINEERING_VERBS = frozenset({
    "architect", "automate", "triage", "profile", "benchmark",
})

# Contextual engineering action verbs that trigger routing when paired with technical context (ISS-12)
CONTEXTUAL_ACTION_VERBS = frozenset({
    "add", "build", "implement", "create", "develop", "design", "migrate", "debug",
    "fix", "deploy", "test", "secure", "configure", "integrate", "setup",
    "wire", "patch", "parse", "instrument", "schedule", "polish", "style",
    "enhance", "craft", "clean", "remove", "strip", "scan", "review", "write", "run",
})

# Combined action verbs set
ACTION_VERBS = STRONG_ENGINEERING_VERBS | CONTEXTUAL_ACTION_VERBS

# Whole-word technical context nouns (checked via token set intersection, never substring match)
TECH_CONTEXT_NOUNS = frozenset({
    "parser", "lexer", "compiler", "interpreter", "cli", "sdk", "api", "middleware",
    "daemon", "worker", "queue", "script", "endpoint", "pipeline", "function",
    "module", "class", "struct", "interface", "component", "modal", "button",
    "form", "table", "chart", "layout", "page", "screen", "view", "router",
    "route", "server", "client", "service", "controller", "repository", "schema",
    "migration", "query", "index", "cache", "token", "tokens", "session", "cookie",
    "webhook", "socket", "websocket", "dockerfile", "container", "cluster",
    "pod", "deployment", "manifest", "package", "library", "plugin", "extension",
    "hook", "test", "tests", "spec", "suite", "mock", "fixture", "contract",
    "wallet", "vault", "staking", "ledger", "database", "frontend", "backend",
    "timeout", "timeouts", "retry", "retries", "callback", "callbacks", "sql",
    "panel", "panels", "spacing", "gradient", "gradients", "shadow", "shadows",
    "clutter", "noise", "hierarchy", "diff", "kanban", "cve", "vulnerability",
    "vulnerabilities", "leak", "leaks", "cte", "sql", "exception", "traceback",
    "stacktrace", "nullpointerexception", "typeerror", "runtimeerror", "panic",
    "error", "bug", "pyright", "mypy", "grid", "card", "cards", "pr",
})


class CompoundGate:
    """Sub-millisecond prompt complexity gating engine with optional intent cluster fallback."""

    def __init__(
        self,
        enable_semantic_fallback: bool = True,
        route_tier_1: bool = False,
        semantic_provider: Optional[Any] = None,
    ):
        self.enable_semantic_fallback = enable_semantic_fallback
        self.route_tier_1 = route_tier_1
        if enable_semantic_fallback:
            from taxonomy.semantic_gate import IntentClusterFallbackGate
            self._semantic_fallback = IntentClusterFallbackGate(
                min_intent_hits=2,
                semantic_provider=semantic_provider,
            )
        else:
            self._semantic_fallback = None

    def evaluate(self, prompt: str, record_telemetry: bool = True) -> GateResult:
        result = self._evaluate_internal(prompt)
        if record_telemetry:
            from taxonomy.telemetry import telemetry
            telemetry.record_gate(result.tier, result.should_route, result.latency_ms, result.reason)
        return result

    def _evaluate_internal(self, prompt: str) -> GateResult:
        start_time = time.perf_counter()
        clean = prompt.strip()

        # 0. Fast zero-I/O speech-act & directive extraction
        speech = classify_speech_act(clean, max_chars=MAX_PROMPT_CHARS)
        directive = speech.directive
        positive_text = speech.negation.positive_text
        pasted_signals = directive.pasted_signals
        eval_text = f"{positive_text} {pasted_signals}".strip() if pasted_signals else positive_text
        if not eval_text:
            eval_text = directive.directive_text
        lower = eval_text.lower()

        # Explicit non-native /skill slash command bypasses casual/explanation vetoes
        if speech.act == "explicit_slash":
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(should_route=True, tier=2, reason="explicit_slash (tier 2)", latency_ms=elapsed)

        if speech.should_veto:
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(
                should_route=False,
                tier=speech.tier,
                reason=speech.reason or speech.act,
                latency_ms=elapsed,
            )

        # 1. Exact casual match check (Tier 0)
        if lower in CASUAL_EXACT_MATCHES:
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(should_route=False, tier=0, reason="casual_exact_match", latency_ms=elapsed)

        # 2. Casual prefix check (Tier 0)
        for prefix in CASUAL_PREFIXES:
            if lower.startswith(prefix):
                elapsed = (time.perf_counter() - start_time) * 1000
                return GateResult(should_route=False, tier=0, reason="casual_prefix", latency_ms=elapsed)

        # 3. Suppress casual metaphors containing engineering words ("build a habit", "implement a joke") (Tier 0)
        for pat in CASUAL_METAPHOR_PATTERNS:
            if pat.search(eval_text):
                elapsed = (time.perf_counter() - start_time) * 1000
                return GateResult(should_route=False, tier=0, reason="casual_metaphor_suppressed", latency_ms=elapsed)

        # 4. Conceptual explanations (Tier 0)
        for pat in EXPLANATION_PATTERNS:
            if pat.search(eval_text):
                elapsed = (time.perf_counter() - start_time) * 1000
                return GateResult(should_route=False, tier=0, reason="educational_explanation", latency_ms=elapsed)

        # 5. Micro-fixes / targeted single-specialist query (Tier 1, ISS-13)
        for pat in MICRO_FIX_PATTERNS:
            if pat.search(eval_text):
                elapsed = (time.perf_counter() - start_time) * 1000
                if self.route_tier_1:
                    return GateResult(
                        should_route=True,
                        tier=1,
                        reason="micro_fix_targeted (tier 1)",
                        latency_ms=elapsed
                    )
                else:
                    return GateResult(
                        should_route=False,
                        tier=1,
                        reason="micro_fix_bypass (tier 1)",
                        latency_ms=elapsed
                    )

        # 6. Domain Engineering Pattern match (Tier 2 or 3)
        matched_domain = bool(_COMBINED_DOMAIN_PATTERN.search(eval_text))
        matched_ambiguous_domain = (not matched_domain) and bool(_AMBIGUOUS_DOMAIN_PATTERN.search(eval_text))

        # Check action verbs and technical context tokens (ISS-12: preserving 2-letter tokens like 'ui', 'db', 'qa', 'go')
        raw_tokens = re.findall(r"\b[a-z0-9_.-]{2,30}\b", lower)
        words = {t for t in raw_tokens if len(t) >= 3 or t in TECH_2LETTER_TOKENS}
        strong_hits = words.intersection(STRONG_ENGINEERING_VERBS)
        has_strong_action = bool(strong_hits)
        has_clear_strong_action = bool(strong_hits - AMBIGUOUS_ENGINEERING_VERBS)
        has_contextual_action = bool(words.intersection(CONTEXTUAL_ACTION_VERBS))
        has_heavy_action = has_strong_action or has_contextual_action

        # Whole-token technical context check (prevents substring false matches like 'cli' in 'click' or 'class' in 'classic')
        has_tech_context = (
            matched_domain
            or bool(words.intersection(TECH_2LETTER_TOKENS))
            or bool(words.intersection(TECH_CONTEXT_NOUNS))
        )

        # Check for multi-phase / full-stack markers (Tier 3)
        is_tier_3 = (
            "full-stack" in lower or
            "microservice" in lower or
            "monolith" in lower or
            "courtroom" in lower or
            "adversarial" in lower or
            "design system" in lower or
            "load testing" in lower or
            (has_heavy_action and matched_domain and len(words) > 15)
        )

        if matched_domain or (has_heavy_action and has_tech_context):
            tier = 3 if is_tier_3 else 2
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(
                should_route=True,
                tier=tier,
                reason=f"domain_match (tier {tier})",
                latency_ms=elapsed
            )

        if matched_ambiguous_domain:
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(
                should_route=True,
                tier=2,
                reason="ambiguous_domain_match (tier 2)",
                latency_ms=elapsed,
            )

        if has_strong_action:
            # Unambiguous engineering verb present even without explicit domain noun
            elapsed = (time.perf_counter() - start_time) * 1000
            return GateResult(
                should_route=True,
                tier=2,
                reason="action_verb_match (tier 2)" if has_clear_strong_action else "ambiguous_domain_match (tier 2)",
                latency_ms=elapsed
            )

        # 7. Default fallback: check optional intent cluster fallback before bypassing (Tier 0)
        elapsed = (time.perf_counter() - start_time) * 1000
        fallback_res = GateResult(
            should_route=False,
            tier=0,
            reason="default_unmatched",
            latency_ms=elapsed
        )

        if self._semantic_fallback:
            promoted = self._semantic_fallback.evaluate_fallback(eval_text, fallback_res)
            promoted.latency_ms = (time.perf_counter() - start_time) * 1000
            return promoted

        return fallback_res
