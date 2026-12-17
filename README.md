# Skill: Taxonomy Dispatcher

A high-performance, deterministic skill taxonomy indexer, gated lifecycle dispatcher, and complementary pod assembler for AI agent workspaces (such as Claude Code, Cursor, MCP, OpenAI, and Google Antigravity).

Designed to manage **100+ to 5,000+ skills** without context window bloat, LLM routing token taxes, or single-point-of-failure routing. Uses a single lightweight runtime dependency (`pyyaml>=6.0`) with zero external vector DB or cloud LLM API calls by default (plus optional local CPU ONNX semantic embeddings & cross-encoder reranking via `LocalSemanticBrain`, failing open cleanly to pure BM25F when absent).

---

## Key Highlights

- **Pragmatic Speech-Act & Neural Triage Gate (< 0.05 ms fast-path)**: Separates genuine imperative engineering briefs from casual greetings, meta/status/prompting questions, conceptual Q&A, read-only walkthrough deferrals, native IDE slash commands (`/btw`, `/plan`, `/goal`, `/schedule`, `/teamwork`, `/boost`, `/learn`), and negated directives before touching heavy indexes, combining pure-numpy linear neural heads over query embeddings with borderline ONNX NLI verification (`Xenova/nli-deberta-v3-xsmall`).
- **Hybrid BM25F + Local CPU ONNX Semantic Brain v2 (Zero Cloud Cost)**: Combines 2-letter-token-aware BM25F retrieval (`ui`, `ux`, `db`, `ci`, `qa`, `go`, `ai`, `ts`, `pr`), phrase-isolated voice triggers, and engineering-safe lemmatization with universal multi-facet `SKILL.md` distillation (`taxonomy distill`), pure-numpy hierarchical auto-clustering scaling to 500–2,000+ skills, `BAAI/bge-small-en-v1.5` multi-facet contrastive SQLite v4 vector retrieval, batched multi-intent clause decomposition, Stage-2 quantized ONNX cross-encoder reranking (`jinaai/jina-reranker-v1-turbo-en` with MiniLM fallback), and a calibrated meta-scorer.
- **Zero LLM Routing Tokens**: Deterministic routing consumes 0 LLM tokens (\$0.00). Including selected Level-3 bodies plus up to 3 Level-2 runner-up recovery cards, live benchmarks show **72.62% token savings vs. Progressive Discovery** across the 163-prompt dataset (**63.90%** on routed-only prompts) and **93.28% vs. Naive full-catalog injection**.
- **Zero Drift (Single Source of Truth)**: Auto-indexes category, tags, requirements, and conflict metadata directly from `SKILL.md` YAML frontmatter. No hand-maintained JSON registries to fall out of sync.
- **$O(1)$ In-Memory Cache with Composite Manifest Invalidation**: Fast disk scans check file modification times before reading, with composite manifest tokens detecting edits inside monorepo packages.
- **Genuine BM25F Scoring & Code-Aware Tokenization**: Field-weighted Robertson-Spärck Jones IDF, length normalization, term frequency saturation, generic role noun suppression, technical stem protection (`postgres`, `kubernetes`, `solidity`), optional workspace context enrichment (`--files`, `--error`, `git_diff`), and catalog-scaled abstention thresholds.
- **DAG Topological Ordering & Kahn's Algorithm**: Dynamically resolves transitive prerequisites ($A \to B \to C$), detects cyclic dependencies, preserves pre-DAG `primary_skill` attribution, and orders prerequisite instructions strictly ahead of dependents.
- **Single-Authority Category Locking**: Enforces exclusive visual and design authorities (`ui.marketing`, `ui.product`, `ui.cleanup`, `ui.taste`, `ui.design`). When one visual authority is selected, competing authorities are immediately locked out.
- **User Taste Profiles & Deterministic Personalization**: Two-tier hierarchical preference engine (workspace `.taxonomy/taste.json` over user `~/.gemini/taxonomy/taste.json`) with bounded bias ($\pm 3.0$ points), Quality Sentry immunity (`engineering-quality-gate`, `independent-jury`), repo-local self-promotion protection, and explicit `--force` override escape hatch.
- **Complementary Pod Pairing (The Triad Architecture)**: High-level human briefs never stop at 1 isolated skill. The dispatcher recruits complementary, cross-functional partners to form balanced pods (`1–3` skills by default, scaling up to `5` at `100+` skills via `compute_dynamic_budget()`): **Domain Lead + Implementation Engineering + Verification QA**. Micro-tasks (Tier 1) remain strictly capped at 1 skill without padding.
- **Monorepo-Aware Project Fingerprinting**: Scans directory ancestry to true `.git` root or monorepo workspace markers (`pnpm-workspace.yaml`, `turbo.json`, `Cargo.toml`), detecting full-stack repositories and converting hard UI suppression to soft suppression on polyglot briefs.
- **Outcome-Based Empirical Efficacy Telemetry & Process-Safe Persistence**: Measures physical repository mutations (Commit Win +1.0, Retain +0.5, Discard Loss -2.0, Tests $\pm 1.0$, Advisory +0.75) with bounded sigmoid bias ($\pm 1.5$), Bayesian $\text{Beta}(2, 2)$ prior shrinkage, and 30-day recency time decay, protected by cross-process OS file locks (`fcntl.flock` / `msvcrt.locking`).
- **Universal Agent Framework Adapters**: Built-in formatters for Claude Code, Cursor/Windsurf, MCP Tool Router, OpenAI/Anthropic schemas, and Antigravity with 3-tier Progressive Disclosure (Levels 1, 2, 3).
- **SHA-256 Trust Pinning & Hardened Web Workbench**: Filesystem-enforced trust ceilings (`community` < `workspace` < `user` < `builtin`), `taxonomy trust` SHA-256 content-hash approval store, and a local loopback workbench (`127.0.0.1`) with DNS rebinding host checks, strict `Origin` validation on all `POST` endpoints, 256 KB payload caps, and YAML entity-expansion bomb defense.
- **Fail-Open Resilience**: Gracefully handles missing files, malformed YAML, or unclassified skills without interrupting agent workflows.

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/trivediaayush89-cell/Taxonomy.git
cd Taxonomy
pip install -e .
```

### 2. Verify Skills Integrity

Scan and validate local skill frontmatter, acyclic dependencies, and metadata:

```bash
taxonomy check
```

Or run deep self-healing diagnostics:

```bash
taxonomy doctor --fix
```

### 3. Diagnose Gating & Resolution

```bash
# Complex human brief -> resolves complete 3-skill pod
taxonomy explain "Build and design a clean marketing portfolio page"

# Pure backend brief -> resolves backend lead + QA without UI leakage
taxonomy explain "Create a high-performance REST API with FastAPI and PostgreSQL database"

# Casual prompt with engineering words -> suppressed automatically to Tier 0 bypass
taxonomy explain "How do I build a habit of reading code every morning?"
```

### 4. User Taste Profiles & Deterministic Preferences

Personalize skill dispatching using a declarative, zero-token, bounded preference engine:

```bash
# List active hierarchical taste preferences and loaded sources
taxonomy taste list

# Prefer a skill for a category (e.g. UI visual authority)
taxonomy taste set frontend.visual impeccable

# Assign bounded custom weight (-3.0 to +3.0)
taxonomy taste set impeccable 3.0

# Avoid a skill (-3.0 bias)
taxonomy taste avoid unslop

# Ad-hoc one-off preference override via CLI
taxonomy resolve "Build modern pricing card component" --prefer impeccable

# Explain scoring breakdown including lexical, category, and taste bias
taxonomy explain "Build modern pricing card component" --prefer impeccable
```

### 5. Universal Agent Framework Hook

Format prompt dispatches for external agent frameworks and tool routers:

```bash
# Format dispatch for Claude Code
taxonomy hook "Build a FastAPI REST endpoint" --agent claude

# Format dispatch for Cursor / Windsurf
taxonomy hook "Fix CSS layout bug in navbar" --agent cursor

# Format dynamic tool router payload for Model Context Protocol (MCP)
taxonomy hook "Profile memory usage and trace leaks" --agent mcp

# Format Antigravity PreInvocation hook payload (or run via hooks.json: python -m taxonomy.antigravity_hook)
taxonomy hook "Review my diff before shipping" --agent antigravity-hook
```

Antigravity hooks also index on-demand pools (`~/.gemini/taxonomy/pool/`), check `~/.gemini/antigravity/taste.json`, support multi-turn conversation memory + closed-loop `PostToolUse`/`Stop` preference & efficacy attribution, apply repo-aware filtering (`has_ios`, `has_github_workflows`, `has_gbrain`, `has_contracts`, `has_frontend`, plus no-workspace platform guards), and run either fail-open via CLI or sub-25 ms casual / ~35–45 ms semantic-routed via the warm loopback daemon (`taxonomy daemon start`), emitting direct instructions (`<= 10 KB`) or a compact `<taxonomy-shortlist>` (`<= 1.4 KB`) on close ties.

### 6. Automated Accuracy & Token Savings Benchmark

Run empirical accuracy and context reduction benchmarks against our 130-prompt gold-standard dataset:

```bash
taxonomy benchmark
```

### 7. Interactive Web Workbench

Launch the local web workbench to visually simulate prompt routing, inspect category scores, and explore progressive disclosure:

```bash
taxonomy ui
# or use the official alias
taxonomy workbench
```

### 8. Progressive Disclosure Inspection

Inspect skills at 3 distinct token-efficiency disclosure tiers:

```bash
taxonomy inspect engineering-quality-gate --level 1  # Level 1: 0-token name/pointer
taxonomy inspect engineering-quality-gate --level 2  # Level 2: ~93-token summary card
taxonomy inspect engineering-quality-gate --level 3  # Level 3: Full instructions
```

### 9. Empirical Efficacy Leaderboard & Telemetry

Inspect real physical Git retention scores, Bayesian biases, and telemetry metrics:

```bash
# View empirical win-rate leaderboard
taxonomy efficacy list

# View routing telemetry percentiles and query counts
taxonomy stats
```

### 10. Overlap & Redundancy Scanner

Detect redundant skills with overlapping tags and descriptions:

```bash
taxonomy overlap --threshold 0.45
taxonomy unused
```

---

## In-Process Python Integration

Call the dispatcher directly inside orchestrators (e.g., `development-director` or custom agent workflows):

```python
from taxonomy.hook import dispatch_prompt

# Dynamic 5% pod sizing (default):
result = dispatch_prompt("Build and design a clean marketing portfolio page")

if result.gate.should_route:
    for skill in result.selected_skills:
        print(f"Injecting: {skill.name} [{skill.category}] (Score: {result.skill_scores[skill.name].final_score:.2f})")
else:
    print(f"Bypassed routing ({result.gate.reason})")

# Explicit budget override (e.g., exactly 1 skill):
single_res = dispatch_prompt("Quick fix", max_skills=1)
```

Format payloads for agent frameworks programmatically:

```python
from taxonomy.adapters import get_adapter

adapter = get_adapter("claude")
payload = adapter.build_payload(result, prompt="Build and design a clean marketing portfolio page")
print(payload.additional_context)
```

Constrain resolution by development lifecycle stage:

```python
# During architectural design:
arch_res = dispatch_prompt("Design microservice topology", phase="architecture")

# During empirical verification:
qa_res = dispatch_prompt("Run test suite and check coverage", phase="verification")
```

---

## Architecture

```
User Prompt
    │
    ▼
┌────────────────────────────────────────────────────────┐
│ Pragmatic Triage + CompoundGate (< 0.05ms)             │
│ - Speech-act & prompt negation veto (zero disk I/O)    │
│ - Casual exact/prefix & native IDE slash filters       │
│ - Metaphor & pun suppression                           │
│ - Code-aware 2-letter tokens (ui, db, ci, qa, go, ts)  │
└───────────────────────────┬────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
     [Tier 0: Bypass]            [Tier 1: Quick Fix]
  (Return empty / 0 tokens)      (Single Specialist)
                                          │
                                          ▼
                                 [Tier 2/3: Route]
                                          │
                                          ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ SkillResolver Core + Optional Warm Local Semantic Brain v2                 │
│ - Triage: Neural Speech-Act Linear Heads + Borderline ONNX DeBERTa NLI     │
│ - Stage 1: BM25F + Multi-Facet Contrastive BGE-Small RRF + Auto-Clusters   │
│ - Stage 2: Quantized ONNX Jina-Reranker-v1-Turbo (MiniLM Fallback) + Calib │
│ - Multi-Intent Clause Decomposition & Sibling-Cluster Shortlist Diversity  │
│ - Monorepo Fingerprint (iOS/CI/GBrain/Web3/Frontend) & Soft Suppression    │
│ - DAG Kahn's Algorithm Topological Sorting & Cycle Detection               │
│ - Taste Profiles, Bayesian Efficacy & Decayed Online Bradley-Terry Prefs   │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
                     Ranked Pod (1–3 Skills; up to 5 at 100+ skills)
                                      │
                                      ▼
                    Progressive Disclosure Context Builder
                    - Level 3: Full instructions for active skills
                    - Level 2: Summary cards for fallback candidates
```

---

## Empirical Benchmark & Accuracy Results

Evaluated hermetically across **163 author-constructed labeled prompts** (**113** routed + **50** negative casual/bypass prompts) and **27 domain skills** (`taxonomy benchmark`, with `taste`, `efficacy`, and `telemetry` isolated):

| Metric | Measured Result | Benchmark Target | Status |
| :--- | :--- | :--- | :--- |
| **Strict Top-1 Accuracy** | **70.80%** | Strict Pre-DAG Lead | **Measured Baseline (113 routed)** |
| **Strict Precision@K** | **52.80%** | Strict Pod Precision | **Measured Baseline (K <= 3)** |
| **Strict Recall@K** | **87.61%** | Strict Coverage | **Measured Baseline (K <= 3)** |
| **Strict MRR (In-Pod)** | **0.7847** | Strict Rank | **Measured Baseline** |
| **Over-Dispatch Rate** | **38.94%** (44 / 113) | Extraneous Secondary | **Measured Baseline (Down from 48.67%)** |
| **Gate Classification Accuracy** | **100.00%** (163 / 163) | $\ge 95.0\%$ | **PASS** |
| **False Bypass Rate** | **0.00%** (0 / 113) | $\le 5.0\%$ | **PASS** |
| **False Trigger Rate** | **0.00%** (0 / 50) | $\le 5.0\%$ | **PASS** |
| **Precision@K (Lenient)** | **81.56%** | $\ge 70.0\%$ | **PASS (Includes Acceptable Fallbacks)** |
| **Recall@K (Lenient)** | **100.00%** | $\ge 85.0\%$ | **PASS (Includes Acceptable Fallbacks)** |
| **Mean Reciprocal Rank (Lenient MRR)** | **0.9631** | $\ge 0.85$ | **PASS** |
| **Net Token Savings vs. Progressive (All Prompts)** | **72.62%** | $\ge 65.0\%$ | **PASS (143,712 vs. 524,862 tokens)** |
| **Net Token Savings vs. Progressive (Routed Only)** | **63.90%** | Informational | **Includes 111,657 body + 32,055 Level-2 tokens** |
| **Net Token Savings vs. Naive All-Skills** | **93.28%** | $\ge 85.0\%$ | **PASS (143,712 vs. 2,139,375 tokens)** |

- *Progressive Discovery Baseline Reference*: Summary headers across the 27-skill catalog average **93.9 tokens per card**, achieving **75.47%** savings vs. Naive full-catalog injection on its own.
- *Near-Duplicate Stress Suite* ([near_duplicate_dataset.json](benchmarks/near_duplicate_dataset.json) across 12 overlapping skills in 6 sibling pairs): **100.00% Strict Top-1 Accuracy**, **100.00% Strict Precision@K**, **100.00% Strict Recall@K**, **0.00% Over-Dispatch Rate**, **0.00% False Trigger Rate**, **0.00% False Bypass Rate** (`100.00%` Gate Accuracy).
- *Abstention & Threshold Defaults*: Default `min_confidence_threshold = 3.00` at $N=8..27$, scaling logarithmically to `3.72` at $N=100$, `4.99` at $N=1,000$, and `5.87` at $N=5,000$ via `compute_abstention_threshold()`.

### Latency Reality (In-Process vs. Warm Daemon vs. Cold Subprocess)

- **Local In-Process (`SkillResolver.resolve`)**: **`0.31 ms` p50 / `0.46 ms` p95** on the 163-prompt benchmark ($N=27$); synthetic scale fuzzing (`tests/test_scale_benchmark.py`) stays fast with Stage-1 agreement fast-path even at large catalog sizes.
- **Warm Loopback Daemon (`taxonomy daemon start`)**: ~`12–24 ms` casual p50 (`curl.exe`, `0.012 ms` in-process) and ~`33–40 ms` semantic-routed p50 (with preloaded 188-skill catalog, SQLite vector cache, ONNX bi-encoder + MiniLM cross-encoder reranker, and async state/telemetry persistence).
- **Cold CLI Subprocess (`python -m taxonomy.cli hook`)**: ~`350 ms` end-to-end due to Python interpreter startup and YAML import overhead.

---

## Registered CLI Subcommands

The CLI registers **20 subcommands** (19 core commands plus the `workbench` alias for `ui`) under `taxonomy`:

| Subcommand | Description |
| :--- | :--- |
| `fingerprint` | Inspect and auto-detect project tech stack and monorepo workspace alignments |
| `resolve` | Resolve ranked skill pod for a prompt with optional context (`--files`, `--error`) |
| `explain` | Explain gate triage, scoring breakdown, and candidate confidence margins |
| `taste` | Manage user and workspace taste profiles, avoid list, and custom weights |
| `list` | List all skills organized by hierarchical taxonomy category |
| `check` | Verify frontmatter syntax, acyclic dependencies, security findings, and hash pinning |
| `trust` | Manage SHA-256 content-hash skill approvals (`status`, `list`, `approve`, `revoke`) |
| `doctor` | Deep diagnostic inspection, orphan cleanup, and frontmatter self-healing |
| `stats` | Display persistent SRE latency benchmarks, query counters, and percentiles |
| `hook` | Format skill dispatch for external agent frameworks (Claude, Cursor, MCP, OpenAI, Antigravity) |
| `override` | Record developer override of predicted skills in persistent telemetry |
| `efficacy` | Empirical zero-token efficacy telemetry and physical Git attribution leaderboard |
| `inspect` | Progressive disclosure inspection (Level 1: pointer, Level 2: ~93-token card, Level 3: full instructions) |
| `overlap` | Scan for redundant or overlapping skills using Jaccard tag and text similarity |
| `unused` | Audit unpicked, stale, or zero-hit skills |
| `ui` | Launch the local web workbench dark-mode dashboard |
| `workbench` | Official alias for `ui`: launch the local web workbench dashboard |
| `daemon` | Manage the persistent warm loopback daemon (`start`, `stop`, `status`, `serve`) for low-latency hook dispatch |
| `distill` | Distill multi-facet `SKILL.md` profiles, auto-clusters, and dense semantic vectors |
| `benchmark` | Run strict and lenient accuracy, MRR, and Level-2-inclusive token savings benchmark |

---

## Test Suite

Run the full evaluation suite across all **293** checks (**278** hermetic unit, security, trust-pinning, multiprocess locking, DAG, telemetry, adapter, docs-drift, pragmatics, semantic-brain, hardening, soft-rescue, and scale tests plus **15** live stack, 105-prompt unseen stress-eval, 150-prompt locked blind-eval, 500-skill scale, and warm-daemon checks):

```bash
pytest -v
```

---

## License

This project is open-source software licensed under the [MIT License](LICENSE).
