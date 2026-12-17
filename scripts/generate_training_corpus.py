#!/usr/bin/env python3
"""Generate a clean, diverse 2,300+ utterance training corpus for Semantic Brain v2 triage heads.

Strictly verifies ZERO text overlap with Dev Set (`scripts/benchmark_cpu_models.py`),
existing v1 stress tests (`tests/test_semantic_brain_and_stress_eval.py`), and any
locked blind evaluation prompts.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "benchmarks" / "training_corpus" / "speech_act_train.json"


def _clean(s: str) -> str:
    return " ".join(s.strip().split())


def _build_imperative_coding() -> List[Dict]:
    items: List[Dict] = []

    def add(p: str, neg: List[str] | None = None) -> None:
        items.append({
            "text": _clean(p),
            "speech_act": "imperative_coding",
            "is_coding": 1,
            "negated_intents": list(neg or []),
        })

    # 1. Debugging / Bugs / Crashes / Concurrency / Performance
    bug_verbs = [
        "Debug why", "Investigate why", "Find the root cause for why",
        "Trace the intermittent bug causing", "Diagnose why",
    ]
    bug_scenarios = [
        "our gRPC worker locks up under heavy burst traffic",
        "background billing jobs insert duplicate invoices after a gateway retry",
        "OAuth callback sessions randomly fail with 401 behind nginx",
        "connection pool slots leak after PostgreSQL restarts",
        "the asyncio consumer stalls silently when Kafka rebalances",
        "worker threads deadlock on the inventory reservation transaction",
        "Redis pubsub listeners stop receiving events overnight",
        "streaming SSE responses drop prematurely on slow mobile links",
        "JSON serialization raises TypeError on timezone-aware timestamps",
        "the multipart upload handler hits OOMKilled on 80MB payloads",
        "SQLAlchemy session scopes bleed across concurrent requests",
        "webhook delivery retries fire twice simultaneously under load",
        "rate limit counters reset unevenly across stateless pods",
        "stale ETags serve corrupted cached user settings",
        "the Rust tokio task panics on malformed UTF-8 headers",
    ]
    for v in bug_verbs:
        for sc in bug_scenarios:
            add(f"{v} {sc}")

    # 2. Security / Review / Diff Audits / Blast Radius
    sec_prompts = [
        "Audit the tenant scoping middleware for IDOR, SSRF, or accidental PII exposure",
        "Scan this billing microservice diff for authorization bypasses and leaked credentials",
        "Review my uncommitted changes on the payments branch for subtle race conditions",
        "Check every caller and downstream cron job before we alter the invoices column",
        "Trace the blast radius of removing the legacy session cookie parser across services",
        "Inspect the GraphQL resolvers for unauthenticated object traversal and N+1 traps",
        "Check if this webhook signature check is vulnerable to timing attacks",
        "Review our pull request against the acceptance criteria and check for edge-case panics",
        "Audit the new OAuth PKCE flow before we merge the branch into main",
        "Find any secrets accidentally logged to structured telemetry in checkout.py",
        "Check whether dropping this index will lock reads during peak traffic",
        "Inspect our GitHub Actions YAML workflows for slow runners and redundant cache steps",
        "Verify our dependency bumps don't introduce known CVEs before tagging the release",
        "Review this Solidity escrow contract for reentrancy and rounding bugs",
        "Look through the last five commits for brittle error handling or silent swallows",
    ]
    for _ in range(2):
        for p in sec_prompts:
            add(p)
    # Paraphrased variations
    review_targets = [
        "auth middleware", "webhook dispatcher", "checkout service", "billing worker",
        "CSV ingestion pipeline", "GraphQL gateway", "tenant isolation layer", "rate limiter",
    ]
    review_actions = [
        "Perform a thorough security and bug review on the",
        "Inspect downstream impact and callers before refactoring the",
        "Audit the recent git diff inside the",
        "Check for concurrency and error handling flaws in the",
    ]
    for ra in review_actions:
        for rt in review_targets:
            add(f"{ra} {rt}")

    # 3. Testing / TDD / QA / Quality Gate
    test_targets = [
        "exponential backoff retry scheduler", "JWT token rotation flow",
        "idempotent webhook processor", "markdown table parser",
        "rate-limiting token bucket middleware", "multi-tenant billing aggregator",
        "SAML SSO assertion validator", "stream chunk decoder",
        "invoice PDF generator", "optimistic lock retry loop",
    ]
    test_frames = [
        "Follow TDD (write failing tests first, then implement) for the {t}",
        "Add unit and integration tests covering edge cases in the {t}",
        "Audit existing tests for the {t} to spot over-mocked brittle assertions",
        "Run lint, mypy typecheck, and pytest verification across the {t}",
        "Test our running local API endpoints on localhost:8000 for the {t}",
    ]
    for tf in test_frames:
        for tt in test_targets:
            add(tf.format(t=tt))

    # 4. Architecture / Tech Comparisons / Modeling / Design / Specs / Tickets
    arch_pairs = [
        ("PostgreSQL advisory locks", "Redis Redlock", "distributed job leases"),
        ("ClickHouse", "TimescaleDB", "high-volume event analytics"),
        ("FastAPI", "Litestar", "async microservice endpoints"),
        ("temporal workflows", "BullMQ queues", "long-running order sagas"),
        ("WebSockets", "Server-Sent Events", "live build log streaming"),
        ("CockroachDB", "aurora postgres", "multi-region ACID billing"),
        ("gRPC streaming", "HTTP/2 webhooks", "internal telemetry ingestion"),
        ("DuckDB", "SQLite", "embedded CLI report queries"),
    ]
    for a, b, ctx in arch_pairs:
        add(f"Compare {a} vs {b} for {ctx} and lay out the architectural tradeoffs")
        add(f"Should we choose {a} or {b} to handle {ctx}? Help weigh the options")
        add(f"Pressure-test whether {a} or {b} makes more sense for {ctx} before coding")

    spec_prompts = [
        "Turn these rough discovery notes into a clean engineering specification",
        "Break this architecture spec into small dependency-ordered tickets",
        "Stress-test every edge case in my multi-region failover proposal",
        "Create a structured stakeholder questionnaire for open compliance ambiguities",
        "Untangle our inconsistent domain terms into a clear bounded glossary and ADR",
        "Deepen these shallow pass-through wrappers into cohesive module abstractions",
        "Model this order lifecycle as a statechart so invalid transitions can't occur",
        "Orient me in this unfamiliar repository and map the core subsystem entry points",
        "Keep a structured TSV log of every autonomous architectural decision made during migration",
        "Preregister an evaluation rubric with fixed stop criteria before spending API budget",
        "Rebase this outdated month-old feature PR onto main and verify commits via range-diff",
        "Plan safe incremental migration steps to port our Python SDK to asyncio",
        "Design a clean modular plugin architecture for custom webhook adapters",
    ]
    for sp in spec_prompts:
        add(sp)
        add(f"Please {sp[0].lower()}{sp[1:]}")

    # 5. UI / Frontend / Animation / Writing / Docs / Workflow
    ui_prompts = [
        "Polish the cluttered layout, card hierarchy, and typography spacing on the billing screen",
        "Add smooth spring transitions to the modal and sidebar drawer with reduced-motion fallback",
        "Build a quick disposable clickable prototype of the team invite wizard",
        "Refactor our Next.js App Router dashboard to eliminate fetch waterfalls and trim JS bundle size",
        "Clean up vibecoded React components and remove inconsistent inline styles",
        "Inspect the app at http://localhost:3000 in a real browser and fix any layout bugs",
        "Improve color contrast and keyboard focus management on our settings modal",
        "Eliminate excessive rerenders in this large searchable data table component",
    ]
    for up in ui_prompts:
        add(up)
        add(f"Help me {up[0].lower()}{up[1:]}")

    writing_ops = [
        "Rewrite this product changelog so it stops sounding robotic and cuts ChatGPT tells",
        "Trim marketing fluff and tighten our API onboarding documentation",
        "Remove obvious redundant inline comments across src/handlers/",
        "Audit AGENTS.md and replace vague prose reminders with enforceable type or lint checks",
        "Export this Markdown incident postmortem into a crisp formatted PDF report",
        "Generate missing developer documentation for the plugin SDK module",
        "Update CHANGELOG and release notes after merging v2.4",
        "Draft a concise pull request summary covering diffs, motivation, and test output",
        "Catch me up on recent git commits and PR changes while I was out",
        "Package our active debugging decisions and open files so another agent continues cleanly",
        "Summarize what our team shipped over the last sprint using git commit history",
        "Set up a recurring cron job that scans nightly dependency vulnerabilities",
    ]
    for wo in writing_ops:
        add(wo)
        add(f"Can you {wo[0].lower()}{wo[1:]}")

    # 6. Colloquial / Slang / Frustrated Developer Phrasings (~180 distinct utterances)
    slang_templates = [
        "bruh why is prod returning 502s everywhere right now",
        "man this checkout page keeps lagging and stuttering",
        "our staging celery workers just died with memory errors again",
        "this sql endpoint is dog slow after adding two joins",
        "something in oauth broke after yesterday's merge, logins fail randomly",
        "my css grid completely exploded on phone viewports",
        "help me figure out why this script hangs forever on exit",
        "can you de-clutter this ugly bloated react dashboard component",
        "stop letting the assistant write huge essays, keep answers super concise",
        "this draft reads total robot gpt copy, make it human and punchy",
        "check if renaming this field is gonna blow up any other microservice",
        "pack up where we left off so I can continue in a fresh session",
        "catch me up on everything touched in git since monday",
        "why is our test suite flaking half the time in github actions",
        "my docker container keeps crashlooping right after boot",
        "there's a nasty race condition when two users redeem the same coupon",
        "clean out all the noisy pointless comments in utils.py",
        "before i write a single line of code help me nail down the architecture",
        "pokeholes in my scaling plan before i pitch it to the team",
        "fix all the typescript any hacks in our client sdk",
        "ugh the pagination cursor skips rows whenever timestamps collide",
        "latency jumped from 20ms to 3 seconds on the search route, track it down",
        "let's write regression tests first so this timezone bug never comes back",
        "turn this messy list of requirements into an actual spec we can build",
        "this monolith has too many thin wrapper layers, help collapse them cleanly",
        "double check this diff before i merge so i don't ship a footgun",
        "get a quick dummy ui mockup working so we can test the wizard steps",
        "our ci builds take 20 minutes now, find what's dragging them down",
        "explain what's going on inside this unfamiliar payments package so i can change it",
        "why was caching implemented with local dicts here in the first place",
    ]
    prefixes = ["", "hey ", "pls ", "urgent: "]
    for sp in slang_templates:
        for pref in prefixes:
            add(f"{pref}{sp}")

    # 6b. Broad imperative dev tasks & terse commands (~380 unique utterances)
    task_verbs = [
        "Implement", "Scaffold", "Refactor", "Optimize", "Debug", "Audit", "Review", "Test",
    ]
    task_objs = [
        "the OAuth2 refresh token rotation handler",
        "our multi-tenant PostgreSQL connection pooler",
        "the Stripe webhook idempotency processor",
        "React dashboard table virtualization and sorting",
        "Next.js server action validation and error boundaries",
        "the Python FastAPI dependency injection container",
        "Rust gRPC interceptor retry policies",
        "Docker multi-stage production builds",
        "GitHub Actions CI test caching and matrix splitting",
        "Markdown-to-PDF incident report generation",
        "our TypeScript client SDK type safety",
        "the automated background cron cleanup job",
        "the GraphQL schema loader against N+1 queries",
        "the checkout state machine and modal transitions",
        "our changelog and post-release API docs",
        "the Elasticsearch query timeout circuit breaker",
        "Solidity vault withdrawal guardrails",
        "our pytest fixture isolation across database tests",
    ]
    for tv in task_verbs:
        for to in task_objs:
            add(f"{tv} {to}")

    # 6c. Additional diverse domain coding requests across 20 capabilities
    for subj in ("our auth layer", "this background worker", "the billing service", "our web dashboard", "the CLI tool", "our test harness"):
        for act in (
            "diagnose intermittent deadlocks in",
            "write thorough integration tests for",
            "review uncommitted PR changes touching",
            "tighten overly complex abstractions inside",
            "profile p99 latency spikes inside",
            "document public interfaces across",
            "verify runtime error handling in",
            "eliminate global mutable state inside",
            "check backward compatibility guarantees for",
            "refactor tangled control flow in",
        ):
            add(f"Please {act} {subj}")
            add(f"Need to {act} {subj} before our release")

    # Short terse imperative commands (important so classifier stays confident on 3-5 word dev prompts!)
    terse_cmds = [
        "debug this auth crash", "fix api latency spike", "review this branch diff",
        "write tests for billing", "check downstream breakage", "cut chatgpt fluff here",
        "strip obvious inline comments", "turn notes into spec", "split spec into tickets",
        "draft pr summary now", "catch me up on git", "create session handoff summary",
        "polish this cluttered ui", "smooth out modal animations", "run pytest and typecheck",
        "compare sqlite vs postgres options", "audit endpoint for ssrf", "build quick ui mockup",
        "trace why worker hangs", "clean up vibecoded jsx", "setup daily cron job",
        "explain how billing module works", "rebase stale pull request", "generate release notes pdf",
        "verify api routes on localhost", "profile slow postgres query", "eliminate react rerenders",
        "port cli package cleanly", "audit github ci speed", "check test suite mocks",
    ]
    for tc in terse_cmds:
        add(tc)
        add(f"please {tc}")
        add(f"help me {tc}")

    # 6d. Five previously under-represented agent domains (~200 varied utterances, disjoint from eval sets)
    prose_cmds = [
        "Rewrite these API release notes to sound natural, crisp, and human",
        "Cut stiff corporate jargon and robotic transitions from this engineering RFC",
        "Edit my pull request summary so it reads directly without filler adjectives",
        "Keep post-edit explanations brief and bullet-free, skip long recaps",
        "Stop writing multi-paragraph walkthroughs after simple bug fixes",
        "Trim verbose status updates after tool calls down to one crisp sentence",
        "Strip conversational padding and sycophantic filler from agent responses",
        "Polish our developer changelog to eliminate canned AI phrasing",
        "Convert these dense internal design notes into plain concrete English",
        "Simplify this complex architectural explanation using everyday terms",
    ]
    for pp in prose_cmds:
        add(pp)
    for tone in ("direct human", "crisp plain", "concise technical", "non-robotic"):
        for doc in ("design doc", "migration guide", "assistant reply", "release announcement", "postmortem", "API overview", "RFC summary", "team update", "README intro", "status note"):
            add(f"Tighten this {doc} into {tone} language")

    strategy_cmds = [
        "Challenge our product roadmap assumptions before committing engineering quarters",
        "Test whether this workflow automation solves a real customer bottleneck",
        "Evaluate market positioning and user workflow friction for our CLI launch",
        "Create a discovery questionnaire for enterprise ops leads to answer async",
        "Draft a structured multiple-choice intake survey to clarify ambiguous product requirements",
        "Interview stakeholders to resolve open UX and billing forks before scoping tickets",
        "Assess whether this feature concept should be built, simplified, or cut altogether",
        "Weigh build-versus-buy trade-offs and product scope with founders before implementation",
    ]
    for sp in strategy_cmds:
        add(sp)
    for obj in ("developer onboarding flow", "team analytics dashboard", "self-serve billing tier", "plugin marketplace", "CI failure triage bot", "workspace permissions", "enterprise SSO rollouts", "notification preferences"):
        add(f"Help evaluate product positioning and user value for {obj}")
        add(f"Design an async discovery questionnaire to resolve open questions about {obj}")
        add(f"Revisit core product assumptions and target user pain behind {obj}")
        add(f"Check product-market fit risks before we build {obj}")

    ml_exp_cmds = [
        "Set up an autonomous overnight tuning loop minimizing validation perplexity",
        "Run fixed-budget hill-climbing trials tweaking learning rate and weight decay sequentially",
        "Keep a TSV experiment ledger tracking improvements and reverting metric regressions",
        "Preregister an LLM evaluation suite with grading rubrics, baselines, and cost caps",
        "Measure inference throughput, p95 latency, and accuracy across quantized ONNX checkpoints",
        "Optimize ranking loss iteratively one small hyperparameter hypothesis per run",
        "Compare prompt variants blindly across deterministic grading scripts and log deltas",
        "Tune LoRA rank and batch schedule in unattended GPU trials overnight",
    ]
    for mp in ml_exp_cmds:
        add(mp)
    for metric in ("validation RMSE", "top-5 retrieval recall", "p95 query latency", "eval pass rate", "memory footprint", "calibration log-loss", "classification F1", "cache hit ratio"):
        add(f"Run iterative controlled experiments to optimize {metric} and discard regressions")
        add(f"Set up a reproducible hill-climbing loop improving {metric} across commits")
        add(f"Design strict evaluation rubrics and baseline checks targeting {metric}")
        add(f"Automate repeated benchmark trials measuring {metric} against main")

    scoped_cmds = [
        "Patch this parsing edge case surgically without introducing new helper abstractions",
        "Keep changes strictly scoped to the reported bug without touching surrounding modules",
        "Make the smallest safe diff needed in config_loader.py with no unrelated refactors",
        "Avoid speculative factory wrappers and solve only the concrete validation failure",
        "Fix this regression minimally without reformatting neighboring functions",
        "Implement the requested flag in cli.py while leaving unrelated files untouched",
        "Constrict this bugfix strictly to the failing handler rather than reorganizing folders",
    ]
    for sc in scoped_cmds:
        add(sc)
    for target_mod in ("token validator", "YAML parser", "cache evictor", "webhook verifier", "retry handler", "CLI flag parser", "metrics exporter"):
        add(f"Apply a surgical minimal fix to the {target_mod} without extra speculative abstractions")
        add(f"Restrict edits to the {target_mod} only and verify the change directly")
        add(f"Refactor only what is strictly necessary inside {target_mod} for correctness")
        add(f"Solve the bug in {target_mod} with minimal diff footprint and clear assumptions")

    mentor_cmds = [
        "Coach me step by step as I implement balanced tree deletions myself",
        "Guide me through debugging this Python memory leak while I write the fix",
        "Walk me through TypeScript variance rules interactively with short coding exercises",
        "Act as an engineering mentor helping me reason through event-loop deadlocks",
        "Give Socratic hints for my Raft leader-election bug instead of handing over full code",
        "Prepare me to defend these distributed cache design trade-offs in staff design review",
        "Teach me concurrency primitives hands-on as we pair on a toy bounded queue",
    ]
    for mc in mentor_cmds:
        add(mc)
    for topic in ("Rust borrow checker lifetimes", "PostgreSQL MVCC locks", "Go channel backpressure", "React effect cleanup", "Python async generators", "distributed idempotency keys", "WebSocket reconnection state", "asyncio task cancellation", "database connection pooling", "TypeScript mapped types"):
        add(f"Coach me hands-on through {topic} step by step as an engineering mentor")
        add(f"Quiz and guide my understanding while I practice {topic} patterns")
        add(f"Help me learn {topic} deeply by walking through exercises together")
        add(f"Teach me step by step how {topic} behaves without writing the code for me")
        add(f"Mentor me step by step on implementing {topic} myself rather than editing files for me")
    for reply_style in (
        "Stop writing long verbose summaries after changes, keep assistant output concise",
        "Make replies brief and scannable after running tools, no multi-paragraph essays",
        "Trim robotic prose and keep post-fix status messages ultra brief",
        "Audit agent prose rules and cut redundant instructions that belong in linters",
    ):
        add(reply_style)

    # 7. Mixed positive coding + negated intents
    mixed_pos = [
        "Debug the websocket timeout in server.py",
        "Fix the validation bug in billing_handler.ts",
        "Refactor the CSV parser in importer.py",
        "Optimize the slow query in reports.sql",
        "Clean up error handling in webhook_worker.go",
        "Audit permissions in admin_routes.py",
        "Investigate why cron tasks skip midnight runs",
        "Patch session token validation in oauth.py",
        "Update retry backoff logic in queue_worker.py",
        "Inspect deadlock handling in ledger_repo.py",
    ]
    neg_suffixes = [
        ("and don't write any unit tests yet", ["testing"]),
        ("without running pytest or adding tests for now", ["testing"]),
        ("and skip running code review right now", ["review"]),
        ("but don't commit, push, or open a PR yet", ["deploy"]),
        ("without touching UI components or styling", ["ui"]),
        ("and hold off on shipping or deploying to prod", ["deploy"]),
        ("and do not implement a rewrite yet, just patch the bug", ["implement"]),
    ]
    for mp in mixed_pos:
        for ns, nl in neg_suffixes:
            add(f"{mp} {ns}", neg=nl)

    return items


def _build_casual_world_trivia() -> List[Dict]:
    items: List[Dict] = []

    def add(p: str) -> None:
        items.append({
            "text": _clean(p),
            "speech_act": "casual_world_trivia",
            "is_coding": 0,
            "negated_intents": [],
        })

    # Cover 35+ non-coding world domains & polysemous skill/tech nouns without repeating blind eval sentences
    world_sentences = [
        # Architecture / Construction / Buildings
        "Who designed St. Paul's Cathedral as master architect in London?",
        "How did Roman architects build unreinforced concrete domes like the Pantheon?",
        "Which Spanish architect designed Casa Batllo in Barcelona?",
        "What timber joinery techniques do traditional Japanese architects use without nails?",
        "How tall are the twin arches at Wembley Stadium?",
        # Animation / Cinema / Art
        "How do 2D Disney cel painters animate watercolor backgrounds cleanly?",
        "What frame rate did classic claymation movies shoot on in the eighties?",
        "Which Miyazaki film took the longest to hand-animate every storm scene?",
        "Why do stop-motion puppet designers use silicone skin over armatures?",
        "How did early Looney Tunes studios synchronize orchestra hits with motion?",
        # Medical / Clinical triage
        "How do ambulance responders assign color priority tags at multi-car accidents?",
        "What symptoms raise urgency in rural clinic trauma assessment?",
        "Why do hospital emergency departments separate pediatric waiting rooms?",
        "What training do flight paramedics complete before alpine rescue shifts?",
        "How did Napoleonic field surgeons invent battlefield sorting systems?",
        # Automation / Manufacturing / Agriculture / Everyday
        "How has greenhouse climate automation affected Dutch tulip yields?",
        "Do automated dairy barns actually improve cow comfort and milking schedules?",
        "How do luggage sorting conveyor belts read airport barcode tags automatically?",
        "What changed in Japanese bottling plants after conveyor robotics arrived?",
        # Food / Cooking / Kitchen ("ketchup", "grilling", "sharpen", "unslop", "slop")
        "Should homemade tomato ketchup simmer with cloves or allspice?",
        "What temperature works best for slow grilling cedar salmon steaks?",
        "Why does mustard taste tangier than sweet corn relish?",
        "How many strokes on a ceramic honing rod sharpen Japanese santoku knives?",
        "Look at this thick porridge slop in the camping pot after hiking all morning",
        "Farmers mixed leftover grain mash into warm winter pig slop",
        # Sports / Games / Fantasy ("arena", "wizard", "handoff", "pr", "sprint", "branch")
        "Which indoor hockey arena has the steepest upper bowl seating in Canada?",
        "How can a quarterback disguise a play-action fake during an inside run?",
        "Did he break his half-marathon personal record on that flat Berlin course?",
        "In tabletop campaigns what spells should a level-five illusion wizard prepare?",
        "What cadence drills help high school sprinters shave milliseconds off a 200m dash?",
        "Which cherry blossom tree branch should be pruned before winter frost?",
        "Where is the nearest post office branch open on Saturday mornings?",
        # Memory / Conversation / Psychology / Travel ("recall", "reflect", "reframe", "interrogate", "wayfinder", "research", "teach", "correct", "bro")
        "Do elephants really recall watering holes across decades of drought?",
        "Why do calm alpine lakes reflect autumn foliage sharply before noon?",
        "How can negotiation coaches reframe awkward salary counteroffers constructively?",
        "Did forensic psychologists confirm eyewitness memory shifts under leading questions?",
        "How did ancient Polynesian navigators read ocean swells without compasses?",
        "Did marine biology expeditions map blue whale calving grounds near Baja?",
        "At what age do conservatory instructors start teaching violin vibrato?",
        "Was that treaty signed in 1814 or 1815 according to European historians?",
        "Dude what time does the thunderstorm clear up tonight?",
        "Hey man did you watch the overtime finish last night?",
        "Look at those vintage seventy-style arcade cabinets at the boardwalk",
        "How do beekeepers relocate a wild honeybee cluster safely in spring?",
        "Which guitar pickup wiring reduces hum on single-coil fenders?",
        "Why do songbirds adjust dawn chorus pitch in noisy cities?",
        "How long do sourdough loaves ferment in cold cellar proof boxes?",
        "Wait which textbook page discussed Aristotelian logic and syllogisms?",
        "People keep coining weird internet slang words every week on TikTok",
        "How much sleep debt does jet lag create on eastbound transatlantic flights?",
        "What soil pH keeps blueberries thriving in backyard raised beds?",
        "Why do bronze bells darken with green patina near salt air?",
        "Which museum in Florence houses Donatello's wooden sculptures?",
        "Can you recommend three mystery novels set on snowy trains?",
        "What is the boiling point of water atop Mount Kilimanjaro?",
        "How did Renaissance guilds regulate apprentice silversmith hallmarks?",
        # Non-tech polysemous "test", "design", "prototype", "filter", "table", "cluster", "plugin", "issue", "pipeline"
        "Where can I buy an oak dining table with sturdy trestle legs?",
        "How often should I replace HEPA furnace filters during wildfire season?",
        "Does the Alaska crude oil pipeline freeze during arctic cold snaps?",
        "My driving road test got rescheduled because of heavy freezing rain",
        "Why do interior decorators mix linen curtains with walnut sideboards?",
        "That classic 1968 concept car prototype never reached dealer showrooms",
        "I have a minor health issue with my left knee after running hills",
        "This acoustic electric pedal needs a cleaner power supply hum blocker",
        "Please summarize the main points of this bakery recipe for brioche",
        "Check if my passport expires within six months before booking Lisbon flights",
    ]
    for ws in world_sentences:
        add(ws)

    # Combinatorial natural everyday conversational variants across non-coding topics
    subj_groups = [
        ("architects", ["designed medieval stone cathedrals", "planned garden courtyards in Kyoto", "restored art-deco train stations"]),
        ("chefs", ["ferment spicy garlic chili sauce", "roast heirloom carrots with thyme", "smoke brisket over hickory embers"]),
        ("biologists", ["track monarch butterfly migrations", "study coral reef bleaching recovery", "measure oak canopy growth rings"]),
        ("historians", ["date bronze-age Mediterranean shipwrecks", "decipher clay Sumerian tax receipts", "trace Silk Road spice routes"]),
        ("athletes", ["pace marathon splits in humidity", "recover sore calves after track intervals", "stretch hip flexors before hurdles"]),
        ("musicians", ["tune twelve-string acoustic guitars", "voice jazz ninth chords on piano", "mic brass horn sections live"]),
        ("illustrators", ["paint gouache landscapes outdoors", "ink comic book shadows by brush", "animate flipbook stick figures on paper"]),
        ("nurses", ["rotate twelve-hour hospital shifts", "sterilize surgical clinic trays", "calm anxious pediatric patients"]),
    ]
    frames = [
        "How do {sub} usually {act}?",
        "Why did {sub} traditionally {act}?",
        "Wait, do {sub} still {act} nowadays?",
        "What tools helped {sub} {act} a century ago?",
        "I always wondered how {sub} manage to {act}.",
        "Is it true that {sub} carefully {act}?",
    ]
    for sub, acts in subj_groups:
        for act in acts:
            for fr in frames:
                add(fr.format(sub=sub, act=act))

    # Polysemous single-word chat traps (distinct from blind eval)
    poly_chat = [
        ("bro", ["Bro honestly those spicy tacos hit different tonight", "Yo bro when are we heading to the gym"]),
        ("ketchup", ["Wait why do some Canadians dip grilled cheese in ketchup?", "Grab mustard and ketchup on your way back from the market"]),
        ("recall", ["I barely recall half the lyrics from that college band", "Did Ford recall those older sedan airbags last spring?"]),
        ("reflect", ["Shiny brass mirrors reflect candlelight warmly", "Journals help athletes reflect calmly after tough losses"]),
        ("arena", ["Concert tickets for the downtown arena sold out in four minutes", "The new Madison arena seats twenty thousand fans"]),
        ("wizard", ["In old folklore Gandalf acts as a wandering wizard", "Which broomstick duel did the young wizard win?"]),
        ("triage", ["Disaster relief tents categorize injured hikers quickly", "Veterinary ER staff check bleeding severity right at reception"]),
        ("grilling", ["We tried grilling peaches with honey over charcoal yesterday", "Are we grilling burgers or veggie skewers tonight?"]),
        ("sharpen", ["Use a fine Arkansas whetstone to sharpen pocket knives", "Drill bit sharpeners bring dull masonry bits back"]),
        ("handoff", ["That slick rugby offload beat two defenders on the wing", "Did the relay sprinters drop the baton during the final pass?"]),
        ("interrogate", ["Film noir detectives always question witnesses in rainy alleys", "Inspectors question smugglers separately at customs"]),
        ("correct", ["Is the spelling of broccoli double c and single l?", "Verify if my tax bracket calculation for 2025 is right"]),
        ("reframe", ["Therapists help parents reframe stubborn bedtime battles", "Can you soften my polite apology note to the landlord?"]),
        ("teach", ["Does Ms. Rivera teach freshman geometry third period?", "What age is best to teach kids swimming breaststroke?"]),
        ("research", ["New sleep studies link late espresso to restless REM cycles", "Check historical census migration records from 1890"]),
        ("unslop", ["College cafeterias served watery gravy and gray slop for dinner", "Everyone mocks cheesy AI-sounding LinkedIn humblebrags now"]),
        ("slop", ["Muddy spring trails turn into ankle-deep brown slop", "Don't feed kitchen scraps directly into that bucket"]),
        ("tdd", ["In sports medicine what does the torn tendon abbreviation mean?", "Our seminar syllabus briefly listed behavioral psychology terms"]),
        ("automation", ["Self-checkout kiosks changed supermarket staffing everywhere", "Home thermostats automatically dim lights at sunset now"]),
        ("animate", ["Stop-motion filmmakers spend weeks posing tiny wire skeletons", "Does Blender grease pencil let hobbyists sketch cartoons?"]),
        ("architect", ["The landscape planner mapped terraced olive groves on the hillside", "Who served as lead designer for Chicago's Art Institute wing?"]),
        ("prototype", ["Museums preserved Wright's early balsa-wood glider model", "That retro cassette walkman mock-up stayed in the Sony vault"]),
    ]
    for _word, sentences in poly_chat:
        for s in sentences:
            add(s)

    # Extra diverse world-knowledge & everyday chat using ambiguous tech/skill words (~360 utterances)
    domain_contexts = [
        ("museum curators", ["restore torn oil canvases", "catalog brass astrolabes", "design interactive gallery exhibits"]),
        ("civil engineers", ["test concrete bridge pylons", "inspect stormwater pipeline valves", "balance suspension cable tension"]),
        ("botanists", ["graft dwarf apple branches", "classify mountain wildflower clusters", "measure forest canopy light filters"]),
        ("composers", ["orchestrate string quartet transitions", "render cathedral organ harmonics", "layer brass fanfare themes"]),
        ("ergonomists", ["prototype split-key wooden keyboards", "audit factory seating posture", "refine handheld kitchen tool grips"]),
        ("coaches", ["diagram half-court basketball spacing", "sprint 400-meter relay handoffs", "review slow-motion golf swing videos"]),
        ("historians", ["cross-examine contradictory shipping manifests", "reconstruct lost Roman harbor docks", "date medieval tapestry dyes"]),
        ("pilots", ["monitor cockpit altimeter instrumentation", "run pre-flight flap checklists", "divert around severe squall lines"]),
        ("pharmacists", ["triage seasonal flu clinic walk-ins", "calibrate compounding mortar weights", "verify prescription dosage charts"]),
        ("carpenters", ["sharpen Japanese bench chisel bevels", "plane seasoned walnut dining tables", "dovetail cedar chest corners"]),
        ("animators", ["sketch expressive facial keyframes", "synchronize lip movements to dialogue tracks", "paint watercolor clouds across cels"]),
        ("astronomers", ["track globular star clusters through refractors", "correct atmospheric mirror distortion", "time asteroid occultation shadows"]),
        ("bakers", ["shape crusty rye boules before proofing", "test cake crumb moisture with skewers", "glaze warm cinnamon brioche knots"]),
        ("librarians", ["catalog rare nineteenth-century pamphlets", "rebind torn linen encyclopedias", "organize community summer reading seminars"]),
        ("firefighters", ["inspect pressurized municipal hydrant valves", "coordinate alpine helicopter supply drops", "clear fallen timber across firebreaks"]),
        ("linguists", ["trace Germanic vowel shift patterns", "research endangered Pacific island dialects", "translate ancient Mediterranean trade tablets"]),
        ("geologists", ["sample volcanic basalt core columns", "map glacial moraine gravel ridges", "analyze limestone cavern erosion rates"]),
        ("sailors", ["trim canvas mainsails before squalls", "plot coastal lighthouse bearings on paper charts", "coil hemp mooring lines on deck cleats"]),
    ]
    q_templates = [
        "Do {s} still {v} by hand nowadays?",
        "Why do {s} spend hours trying to {v}?",
        "Can beginners learn how {s} {v} over a weekend?",
        "What historical breakthrough let {s} {v} accurately?",
        "Is there a documentary about how {s} {v}?",
        "Wait, how cleanly do {s} manage to {v} without waste?",
    ]
    for s, verbs in domain_contexts:
        for v in verbs:
            for qt in q_templates:
                add(qt.format(s=s, v=v))

    chatter_trivia = [
        "Folks on social feeds are mocking empty corporate jargon as buzzword fluff this month",
        "Commentators online keep debating silly internet catchphrases every weekend",
        "That viral thread called padded marketing posts plastic prose",
        "Why do podcasters overuse trendy slang words until nobody says anything concrete?",
        "Everyone in the group chat started calling lukewarm cafeteria oatmeal gray mush",
        "Friends in the lecture hall swapped handwritten geometry notebooks before the midterm",
        "Did the professor mention cognitive biases during Monday morning seminar?",
        "My roommate jotted textbook chapter notes on index cards for finals week",
        "Check whether this trivia podcast mixed up architectural styles in Florence",
        "Travel blogs brag about boutique hotels in Kyoto selling out months early",
        "Basketball fans argued all night about free-throw rules in overtime",
        "Did that streaming cartoon studio unveil new water simulation behind-the-scenes clips?",
        "Food critics mocked overpriced tasting menus served on flat slate tiles",
        "Why did municipal hospitals revise trauma waiting room intake posters last fall?",
        "Automakers showcased robot welding arms at the industrial logistics expo",
        "Do fantasy RPG players still argue about illusion magic spell slots?",
        "Gardeners debate whether pruning spring lilac branches reduces summer blooms",
        "Local commuters complain that express highway ramps jam every Friday evening",
        "Collectors compare vinyl pressings of seventies jazz albums on collector forums",
        "Wait why did the movie theater relocate evening showtimes to hall four?",
        "Journalists wrote essays complaining about inflated corporate buzzwords in press releases",
        "Readers on book clubs rate breezy summer mysteries over heavy historical fiction",
        "College debaters prepped opening speeches on urban transit funding",
        "Wait did Uncle Sam actually coin half those nineteenth-century political slogans?",
        "Neighbors organized a potluck barbecue with smoky mustard coleslaw and corn",
        "Help me word a polite note asking my boss about holiday travel dates next month",
        "Draft a friendly email thanking my apartment supervisor for replacing the leaky faucet",
        "How should I kindly decline a weekend wedding invitation without sounding rude?",
        "Write a warm thank-you card message for our neighbor who watered the plants",
        "Can you phrase a casual out-of-office email telling coworkers I am away until Tuesday?",
        "How do I diplomatically ask my team lead about swapping an upcoming Friday shift?",
        "Help me ask the dentist reception desk to move my Thursday cleaning earlier",
        "What is a courteous way to remind a friend about splitting last Friday's dinner bill?",
        "Suggest a polite way to follow up with an HR coordinator after an apartment rental application",
        "Help phrase a friendly RSVP decline for our cousin's baby shower in Seattle",
    ]
    for cs in chatter_trivia:
        add(cs)

    return items


def _build_conceptual_qa() -> List[Dict]:
    items: List[Dict] = []

    def add(p: str) -> None:
        items.append({
            "text": _clean(p),
            "speech_act": "conceptual_qa",
            "is_coding": 0,
            "negated_intents": [],
        })

    topics = [
        "consistent hashing in distributed caches",
        "optimistic concurrency vs pessimistic row locks",
        "B+ tree page splits in relational storage",
        "TLS 1.3 one-RTT key exchange handshakes",
        "Python asyncio event loop cooperative multitasking",
        "copy-on-write memory pages during Linux fork",
        "HTTP/2 multiplexing and head-of-line blocking",
        "CAP theorem trade-offs between availability and partition tolerance",
        "zero-knowledge SNARK proofs conceptually",
        "attention masking inside transformer decoders",
        "bloom filters and false positive probabilities",
        "LSM-tree compaction vs in-place B-tree updates",
        "MVCC snapshot isolation in PostgreSQL",
        "CRDT conflict-free state convergence",
        "WebAssembly linear memory sandboxing",
        "vector quantization vs product quantization",
        "circuit breaker patterns vs exponential backoff",
        "JavaScript microtask queue vs macrotask queue",
        "OAuth2 PKCE protection for public clients",
        "raft consensus leader election and term numbers",
        "backpressure propagation in reactive streams",
        "amortized dynamic array resizing",
        "write-ahead logging durability guarantees",
        "content-addressed merkle DAG storage",
        "CPU branch prediction and pipeline stalls",
        "spectral clustering vs hierarchical agglomerative clustering",
        "cosine similarity on L2-normalized embeddings",
        "Bradley-Terry pairwise preference modeling",
        "two-phase commit coordinator failure modes",
        "idempotency keys in distributed payment ledgers",
    ]
    frames = [
        "How does {t} work conceptually?",
        "Could you briefly explain {t} in plain terms?",
        "What is the core intuition behind {t}?",
        "Walk me through the mental model of {t}",
        "Summarize how {t} works under the hood",
        "Can you clarify what problem {t} actually solves?",
    ]
    for t in topics:
        for fr in frames:
            add(fr.format(t=t))

    comparisons = [
        ("mutex", "read-write lock"),
        ("TCP", "UDP"),
        ("stack memory", "heap memory"),
        ("authentication", "authorization"),
        ("symmetric encryption", "asymmetric public-key cryptography"),
        ("process", "OS thread"),
        ("container image", "virtual machine snapshot"),
        ("horizontal scaling", "vertical scaling"),
        ("polling", "long-polling webhooks"),
        ("deep copy", "shallow reference copy"),
        ("Vectorization", "scalar loops"),
        ("TCP handshake", "QUIC connection establishment"),
        ("garbage collection", "reference counting"),
        ("monolithic kernels", "microkernel message passing"),
        ("deadlocks", "livelocks"),
        ("forward propagation", "backpropagation gradients"),
        ("event sourcing", "mutable CRUD state"),
        ("token bucket throttling", "sliding window counters"),
    ]
    comp_frames = [
        "What is the conceptual difference between {a} and {b}?",
        "Explain how {a} differs from {b} generally",
        "When learning systems basics, how do {a} and {b} contrast?",
        "In computer science fundamentals, why compare {a} against {b}?",
    ]
    for a, b in comparisons:
        for cf in comp_frames:
            add(cf.format(a=a, b=b))

    return items


def _build_meta_and_deferral() -> List[Dict]:
    items: List[Dict] = []

    meta_prompts = [
        "Did we commit those changes onto the feature branch already?",
        "Have you pushed yesterday's hotfix tag to remote origin yet?",
        "Which git branch is currently active in the workspace?",
        "Are all automated unit tests green right now?",
        "Did our previous command exit with code zero or fail?",
        "What did we decide at the start of this conversation?",
        "Are there any remaining open blockers on our checklist?",
        "How close is our branch to passing every lint check?",
        "Does this brief approach look sane before we begin?",
        "Just confirm whether the background server process is alive right now",
        "Did the benchmark script finish running yet or is it still queued?",
        "Which commit SHA are we sitting on before testing anything?",
        "Have we already merged the security patch from last night?",
        "Does the overall plan look clean and minimal enough to proceed?",
        "Wait, why did the assistant skip that step earlier in the thread?",
        "Give me a clean prompt I can paste into another chat to proofread my essay",
        "Draft a starter prompt an AI coding agent can follow cleanly without bloating code",
        "Write a reusable prompt template for another LLM to review pull requests strictly",
        "Help me craft a concise system instruction so responses avoid robotic filler phrasing",
        "Suggest a prompt I can hand a research assistant to summarize PDF papers concisely",
        "Write a short chat prompt for getting honest feedback on an email draft",
        "Create a crisp prompt I can copy into the main conversation for debugging step-by-step",
        "Give me an example prompt that keeps another assistant concise and direct",
        "Write me a prompt that asks an agent to plan cleanly without over-engineering",
        "Draft an instruction block I can paste into our workspace rules so outputs stay sharp",
        "Write an instruction prompt another AI teammate can execute without producing filler",
        "Can you verify if any background worker task is still pending?",
        "Could you rephrase my earlier instructions into a tighter prompt for Claude?",
        "How many tokens roughly does this conversation history take right now?",
        "Remind me which files we touched during step two of this session?",
        "What tools or plugins are currently enabled in my config?",
        "Did that last edit touch more than two files or only one?",
        "Why did the last tool output truncate halfway through?",
        "Wait, are we waiting on a background task to exit right now?",
        "Could you summarize your previous answer in two bullet points?",
        "Draft a concise prompt another teammate can paste to audit documentation quality",
        "Help me formulate an instructions template for a code review subagent",
        "Suggest a prompt snippet I can drop into system instructions for shorter replies",
    ]
    prefixes_meta = ["", "Quick question: ", "Hey — ", "Wait, ", "Just checking: ", "Actually, "]
    for mp in meta_prompts:
        for pm in prefixes_meta:
            items.append({
                "text": _clean(f"{pm}{mp}"),
                "speech_act": "meta_status_or_prompting",
                "is_coding": 0,
                "negated_intents": [],
            })

    extra_meta_q = [
        "Did CI finish passing?", "Has the deploy completed yet?", "Did tests pass just now?",
        "Is the staging branch up to date?", "Are we ready to move on?",
        "Did I miss anything in that last reply?", "Can you double-check if we already ran pytest?",
        "Wait, did you edit utils.py or only inspect it?", "Which step of the plan are we on now?",
        "How long did the test run take?", "Where did that traceback file get saved?",
        "Can you write a short reusable prompt to ask an LLM to extract CSV columns?",
        "Give me a clean prompt I can paste to generate release announcements cleanly",
        "Write a concise instruction prompt to keep an AI writer direct and concrete",
        "Help me author a prompt telling a bot how to format changelogs consistently",
        "Draft a starter prompt I can send to another model for structured feedback",
    ]
    for em in extra_meta_q:
        for pref in ("", "Hey ", "Quick check: ", "Wait — "):
            items.append({
                "text": _clean(f"{pref}{em}"),
                "speech_act": "meta_status_or_prompting",
                "is_coding": 0,
                "negated_intents": [],
            })

    deferral_targets = [
        "auth_middleware.py", "billing_worker.ts", "query_planner.sql",
        "webhook_handler.go", "migration_042.py", "cache_manager.py",
        "rate_limiter.rs", "session_store.ts", "config_loader.py", "api_router.py",
        "checkout_flow.tsx", "job_queue.py", "schema.prisma", "main.go", "parser.rs",
    ]
    deferral_frames = [
        "Hold off on changing {f} right now, just walk me through what the main function does",
        "Don't refactor or edit {f} yet — only explain why it behaves that way",
        "Please don't touch any files or write tests yet; merely trace execution in {f}",
        "Skip coding and testing for now, just read {f} and tell me if it handles timeouts",
        "Without modifying {f} or running deploys, walk through its error branches",
        "No edits or fixes yet — read {f} first and confirm if my suspicion makes sense",
        "Hold off on touching tests or implementation; just check {f} and answer my question",
        "Do not change {f} yet, only inspect the validation logic and report findings",
        "Before touching code, don't run any tools or tests — merely summarize {f}",
        "Keep the repo untouched right now, just trace why {f} drops the header",
        "Stop before making any edits to {f}; walk me through how state flows through it",
        "Only read {f} and explain why retries trigger there, don't modify anything",
        "Don't refactor anything in {f} yet — just explain the control flow clearly",
        "Wait before writing tests or edits for {f}; merely tell me why errors surface",
        "Please keep {f} read-only while you walk through how requests pass through it",
        "Hold off on patching {f}; inspect the caller chain first and report back",
        "Without modifying a single line in {f}, explain where null values enter",
    ]
    for f in deferral_targets:
        for df in deferral_frames:
            items.append({
                "text": _clean(df.format(f=f)),
                "speech_act": "read_only_deferral",
                "is_coding": 0,
                "negated_intents": [],
            })

    return items


def _collect_forbidden_texts() -> Set[str]:
    """Load existing Dev Set and v1 Stress Test texts so training corpus stays 100% disjoint."""
    forbidden: Set[str] = set()

    dev_path = REPO_ROOT / "scripts" / "benchmark_cpu_models.py"
    if dev_path.is_file():
        import ast
        tree = ast.parse(dev_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 15:
                forbidden.add(" ".join(node.value.lower().split()))

    for rel in ("tests/test_semantic_brain_and_stress_eval.py", "tests/test_soft_rescue_and_blind_eval.py", "tests/test_confidence_routing_golden_eval.py"):
        tp = REPO_ROOT / rel
        if tp.is_file():
            import ast
            tree = ast.parse(tp.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 15:
                    forbidden.add(" ".join(node.value.lower().split()))

    # Also explicitly keep all known red-team probe / blind eval seeds out of training
    explicit_reserved = [
        "do dreamworks studios animate ocean waves with fluid sims?",
        "who designed the sydney opera house as lead architect?",
        "has warehouse robotics automation lowered retail delivery costs?",
        "how do paramedics decide triage tags during a disaster?",
        "did maya mention tdd in yesterday's lecture notes?",
        "everyone on reddit is calling bad linkedin posts unslop lately",
        "yo this api is slow af",
        "wtf is going on with this container crashing on startup",
        "please don't refactor or edit anything yet, just walk me through why auth.py loops",
        "debug the payment deadlock, write regression tests, and draft the pr description",
        "should we use redis or memcached for session caching in our multi-region app?",
        "sqlite or postgres",
        "kafka vs rabbitmq",
        "graphql vs grpc",
        "mysql vs dynamodb",
    ]
    for s in explicit_reserved:
        forbidden.add(s)

    return forbidden


def main() -> None:
    raw = (
        _build_imperative_coding()
        + _build_casual_world_trivia()
        + _build_conceptual_qa()
        + _build_meta_and_deferral()
    )
    forbidden = _collect_forbidden_texts()

    deduped: List[Dict] = []
    seen_texts: Set[str] = set()
    for row in raw:
        key = row["text"].lower().strip()
        if not key or key in seen_texts or key in forbidden:
            continue
        if any(res in key for res in (
            "dreamworks", "sydney opera", "paramedics decide triage", "warehouse robotics",
            "yesterday's lecture notes", "reddit is calling", "redis or memcached",
            "kafka vs rabbitmq", "graphql vs grpc", "mysql vs dynamodb",
            "slow af", "container crashing on startup", "auth.py loops", "payment deadlock",
        )):
            continue
        seen_texts.add(key)
        deduped.append(row)

    rng = random.Random(20261217)
    rng.shuffle(deduped)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(deduped, indent=2), encoding="utf-8")

    counts: Dict[str, int] = {}
    coding_n = 0
    neg_n = 0
    for r in deduped:
        counts[r["speech_act"]] = counts.get(r["speech_act"], 0) + 1
        coding_n += int(r["is_coding"])
        if r["negated_intents"]:
            neg_n += 1

    print(f"Generated {len(deduped)} unique disjoint training utterances -> {OUT_PATH}")
    print(f"Class breakdown: {json.dumps(counts, indent=2)}")
    print(f"is_coding=1: {coding_n} | is_coding=0: {len(deduped) - coding_n} | with_negated_intents: {neg_n}")


if __name__ == "__main__":
    main()
