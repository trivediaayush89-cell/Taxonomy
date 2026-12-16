"""Evaluation runner and accuracy benchmarking for skill routing and gating."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from taxonomy.indexer import SkillIndexer
from taxonomy.models import ResolutionResult, SkillMetadata
from taxonomy.resolver import SkillResolver
from taxonomy.taste import TasteProfile


class BenchmarkResult:
    """Aggregated evaluation metrics across a labeled benchmark dataset."""

    def __init__(
        self,
        total_prompts: int,
        gate_accuracy: float,
        false_bypass_rate: float,
        false_trigger_rate: float,
        precision_at_k: float,
        strict_precision_at_k: float,
        recall_at_k: float,
        mrr: float,
        over_dispatch_rate: float,
        token_savings_pct_vs_naive: float,
        token_savings_pct_vs_progressive: float,
        latency_p50_ms: float,
        latency_p95_ms: float,
        latency_p99_ms: float,
        latency_avg_ms: float,
        baseline_comparison: Dict[str, Any],
        query_details: List[Dict[str, Any]],
        strict_recall_at_k: float = 0.0,
        strict_top1_accuracy: float = 0.0,
        strict_mrr: float = 0.0,
    ):
        self.total_prompts = total_prompts
        self.gate_accuracy = gate_accuracy
        self.false_bypass_rate = false_bypass_rate
        self.false_trigger_rate = false_trigger_rate
        self.precision_at_k = precision_at_k
        self.strict_precision_at_k = strict_precision_at_k
        self.recall_at_k = recall_at_k
        self.mrr = mrr
        self.strict_recall_at_k = strict_recall_at_k
        self.strict_top1_accuracy = strict_top1_accuracy
        self.strict_mrr = strict_mrr
        self.over_dispatch_rate = over_dispatch_rate
        self.token_savings_pct_vs_naive = token_savings_pct_vs_naive
        self.token_savings_pct_vs_progressive = token_savings_pct_vs_progressive
        self.latency_p50_ms = latency_p50_ms
        self.latency_p95_ms = latency_p95_ms
        self.latency_p99_ms = latency_p99_ms
        self.latency_avg_ms = latency_avg_ms
        self.baseline_comparison = baseline_comparison
        self.query_details = query_details

    def to_dict(self) -> dict:
        return {
            "total_prompts": self.total_prompts,
            "metrics": {
                "gate_accuracy": round(self.gate_accuracy, 4),
                "false_bypass_rate": round(self.false_bypass_rate, 4),
                "false_trigger_rate": round(self.false_trigger_rate, 4),
                "precision_at_k": round(self.precision_at_k, 4),
                "strict_precision_at_k": round(self.strict_precision_at_k, 4),
                "recall_at_k": round(self.recall_at_k, 4),
                "strict_recall_at_k": round(self.strict_recall_at_k, 4),
                "mrr": round(self.mrr, 4),
                "strict_mrr": round(self.strict_mrr, 4),
                "strict_top1_accuracy": round(self.strict_top1_accuracy, 4),
                "over_dispatch_rate": round(self.over_dispatch_rate, 4),
                "token_savings_pct_vs_naive": round(self.token_savings_pct_vs_naive, 2),
                "token_savings_pct_vs_progressive": round(self.token_savings_pct_vs_progressive, 2),
            },
            "latencies_ms": {
                "p50": round(self.latency_p50_ms, 3),
                "p95": round(self.latency_p95_ms, 3),
                "p99": round(self.latency_p99_ms, 3),
                "avg": round(self.latency_avg_ms, 3),
            },
            "baseline_comparison": self.baseline_comparison,
            "query_details": self.query_details,
        }

    def print_summary(self) -> None:
        print("\n" + "=" * 65)
        print("  SKILL TAXONOMY DISPATCHER — ACCURACY & SRE BENCHMARK")
        print("=" * 65)
        print(f"Total Evaluated Prompts      : {self.total_prompts}")
        print("-" * 65)
        print("ROUTING ACCURACY METRICS:")
        print(f"  Gate Classification Accuracy: {self.gate_accuracy * 100:>6.2f}%")
        print(f"  False Bypass Rate (Missed)  : {self.false_bypass_rate * 100:>6.2f}%")
        print(f"  False Trigger Rate (Casual) : {self.false_trigger_rate * 100:>6.2f}%")
        print(f"  Precision@K (Lenient)       : {self.precision_at_k * 100:>6.2f}%")
        print(f"  Precision@K (Strict)        : {self.strict_precision_at_k * 100:>6.2f}%")
        print(f"  Recall@K (Lenient)          : {self.recall_at_k * 100:>6.2f}%")
        print(f"  Recall@K (Strict)           : {self.strict_recall_at_k * 100:>6.2f}%")
        print(f"  Top-1 Accuracy (Strict)     : {self.strict_top1_accuracy * 100:>6.2f}%")
        print(f"  Mean Reciprocal Rank (MRR)  : {self.mrr:>6.4f}")
        print(f"  Strict MRR (In-Pod)         : {self.strict_mrr:>6.4f}")
        print(f"  Over-Dispatch Rate          : {self.over_dispatch_rate * 100:>6.2f}%")
        print("-" * 65)
        print("TOKEN ECONOMICS & CONTEXT SAVINGS:")
        print(f"  Net Savings vs Naive All-Skills : {self.token_savings_pct_vs_naive:>6.2f}%")
        print(f"  Net Savings vs Progressive Disc: {self.token_savings_pct_vs_progressive:>6.2f}%")
        routed_prog_pct = self.baseline_comparison.get("savings_vs_progressive_routed_only_pct")
        if routed_prog_pct is not None:
            print(f"  Routed-Only vs Progressive Disc: {routed_prog_pct:>6.2f}%")
        naive_tok = self.baseline_comparison.get("naive_total_tokens", 0)
        prog_tok = self.baseline_comparison.get("progressive_total_tokens", 0)
        tax_tok = self.baseline_comparison.get("taxonomy_total_tokens", 0)
        body_tok = self.baseline_comparison.get("taxonomy_body_tokens", tax_tok)
        l2_tok = self.baseline_comparison.get("taxonomy_level2_recovery_tokens", 0)
        avg_card = self.baseline_comparison.get("progressive_summary_tokens_per_skill_avg", 0)
        prog_vs_naive = self.baseline_comparison.get("progressive_vs_naive_savings_pct", 0.0)
        print(f"    - Naive Full-Catalog Injection: {naive_tok:,} total prompt tokens")
        print(f"    - Progressive Summary Headers : {prog_tok:,} tokens (~{avg_card}/card; {prog_vs_naive:.2f}% vs Naive)")
        print(f"    - Taxonomy Gated Dispatch     : {tax_tok:,} total ({body_tok:,} bodies + {l2_tok:,} Level-2 cards)")
        print("-" * 65)
        print("LATENCY DISTRIBUTION (Local In-Process):")
        print(f"  p50 Resolution Latency      : {self.latency_p50_ms:>6.3f} ms")
        print(f"  p95 Resolution Latency      : {self.latency_p95_ms:>6.3f} ms")
        print(f"  p99 Resolution Latency      : {self.latency_p99_ms:>6.3f} ms")
        print(f"  Average Resolution Latency  : {self.latency_avg_ms:>6.3f} ms")
        print("=" * 65 + "\n")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars per token, normalized to LF)."""
    if not text:
        return 0
    return max(1, len(text.replace("\r\n", "\n")) // 4)


class BenchmarkRunner:
    """Executes evaluation benchmarks over labeled dataset and skill catalogs."""

    def __init__(
        self,
        dataset_path: Path,
        catalog_path: Path,
        max_skills: int = 3,
        enable_triad: bool = False,
        include_level2_recovery_cards: bool = True,
        max_recovery_cards: int = 3,
    ):
        self.dataset_path = Path(dataset_path)
        self.catalog_path = Path(catalog_path)
        self.max_skills = max_skills
        self.enable_triad = enable_triad
        self.include_level2_recovery_cards = include_level2_recovery_cards
        self.max_recovery_cards = max_recovery_cards

        self.indexer = SkillIndexer([self.catalog_path])
        self.indexer.scan()
        # Hermetic isolation: never read ambient workspace/user taste, efficacy, or approval state
        self.resolver = SkillResolver(
            self.indexer,
            max_skills=self.max_skills,
            taste_profile=TasteProfile(),
            enable_efficacy_bias=False,
            efficacy_tracker=None,
            enable_triad=self.enable_triad,
            approval_store=None,
            require_skill_approval=False,
            semantic_provider=None,
        )

        # Precompute empirical token footprints for the catalog
        self.skill_body_tokens: Dict[str, int] = {}
        self.skill_summary_tokens: Dict[str, int] = {}
        for skill in self.indexer.all_skills:
            body = skill.get_full_instructions()
            summary = json.dumps(skill.to_summary())
            self.skill_body_tokens[skill.name] = estimate_tokens(body)
            self.skill_summary_tokens[skill.name] = estimate_tokens(summary)

        self.total_catalog_body_tokens = sum(self.skill_body_tokens.values())
        self.total_catalog_summary_tokens = sum(self.skill_summary_tokens.values())

    def _select_recovery_cards(self, res: ResolutionResult, selected_names: List[str]) -> List[str]:
        """Select up to max_recovery_cards runner-up candidates matching cmd_hook Level-2 injection."""
        if not self.include_level2_recovery_cards or self.max_recovery_cards <= 0 or not selected_names:
            return []
        sel_set = set(selected_names)
        fallbacks: List[str] = []
        scored_runners = sorted(
            (n for n, sc in res.skill_scores.items() if n not in sel_set and sc.final_score > 0),
            key=lambda n: (-res.skill_scores[n].final_score, n),
        )
        for name in scored_runners:
            sk = self.indexer.get_skill(name)
            if sk and sk.status != "deprecated" and not self.resolver._is_skill_trust_blocked(sk):
                fallbacks.append(name)
                if len(fallbacks) >= self.max_recovery_cards:
                    return fallbacks
        for s in self.indexer.all_skills:
            if (
                s.name not in sel_set
                and s.name not in fallbacks
                and s.status != "deprecated"
                and not self.resolver._is_skill_trust_blocked(s)
            ):
                fallbacks.append(s.name)
                if len(fallbacks) >= self.max_recovery_cards:
                    break
        return fallbacks

    def run(self) -> BenchmarkResult:
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        total_prompts = len(dataset)
        gate_correct = 0
        false_bypasses = 0
        false_triggers = 0
        total_expected_gated = 0
        total_expected_casual = 0

        routed_queries = 0
        precision_sum = 0.0
        strict_precision_sum = 0.0
        recall_sum = 0.0
        strict_recall_sum = 0.0
        strict_top1_hits = 0
        mrr_sum = 0.0
        strict_mrr_sum = 0.0
        mrr_count = 0
        over_dispatch_count = 0

        latencies: List[float] = []
        query_details: List[Dict[str, Any]] = []

        naive_total_tokens = 0
        progressive_total_tokens = 0
        taxonomy_total_tokens = 0
        taxonomy_body_tokens = 0
        taxonomy_level2_recovery_tokens = 0
        progressive_routed_only_tokens = 0
        taxonomy_routed_only_tokens = 0

        for item in dataset:
            prompt = item["prompt"]
            expected_gate = bool(item.get("expected_gate", True))
            expected_skills = set(item.get("expected_skills", []))
            acceptable_fallbacks = set(item.get("acceptable_fallbacks", []))
            valid_targets = expected_skills | acceptable_fallbacks

            if expected_gate:
                total_expected_gated += 1
            else:
                total_expected_casual += 1

            start_t = time.perf_counter()
            res = self.resolver.resolve(prompt, record_telemetry=False)
            duration_ms = (time.perf_counter() - start_t) * 1000.0
            latencies.append(duration_ms)

            # A query is actively routed if gate said should_route and resolver did not abstain
            actual_gate = res.gate.should_route and not res.abstained
            selected_names = [s.name for s in res.selected_skills]

            # 1. Gate Accuracy Metrics
            if actual_gate == expected_gate:
                gate_correct += 1
            if expected_gate and not actual_gate:
                false_bypasses += 1
            if not expected_gate and actual_gate:
                false_triggers += 1

            # 2. Token Calculations
            # Baseline 1 (Naive): Injects all skills in catalog regardless of prompt
            naive_tokens = self.total_catalog_body_tokens
            naive_total_tokens += naive_tokens

            # Baseline 2 (Progressive): Injects all skill summaries, plus full body for routed skills
            prog_tokens = self.total_catalog_summary_tokens + sum(
                self.skill_body_tokens.get(name, 500) for name in selected_names
            )
            progressive_total_tokens += prog_tokens

            # Taxonomy: 0 tokens if bypassed; if routed, selected bodies + Level-2 runner-up recovery cards
            if actual_gate and selected_names:
                body_tok = sum(self.skill_body_tokens.get(name, 500) for name in selected_names)
                recovery_names = self._select_recovery_cards(res, selected_names)
                l2_tok = sum(self.skill_summary_tokens.get(name, 90) for name in recovery_names)
                tax_tok = body_tok + l2_tok
                taxonomy_body_tokens += body_tok
                taxonomy_level2_recovery_tokens += l2_tok
                progressive_routed_only_tokens += prog_tokens
                taxonomy_routed_only_tokens += tax_tok
            else:
                tax_tok = 0
            taxonomy_total_tokens += tax_tok

            # 3. Routing Quality Metrics (for queries expected to be routed)
            p_lenient = 1.0 if not expected_gate and not actual_gate else 0.0
            p_strict = 1.0 if not expected_gate and not actual_gate else 0.0
            r = 1.0 if not expected_gate and not actual_gate else 0.0
            query_mrr = 0.0

            if expected_gate:
                if actual_gate and selected_names:
                    routed_queries += 1

                    # Lenient Precision (expected or acceptable fallbacks)
                    valid_hits = sum(1 for s in selected_names if s in valid_targets)
                    p_lenient = valid_hits / len(selected_names)
                    precision_sum += p_lenient

                    # Strict Precision (expected skills only)
                    strict_hits = sum(1 for s in selected_names if s in expected_skills)
                    p_strict = strict_hits / len(selected_names)
                    strict_precision_sum += p_strict

                    # Recall (proportion of expected target skills captured in selected_names)
                    if expected_skills:
                        selected_set = set(selected_names)
                        captured = len(selected_set & valid_targets)
                        r = min(1.0, captured / len(expected_skills))
                        recall_sum += r
                        strict_captured = len(selected_set & expected_skills)
                        strict_recall_sum += min(1.0, strict_captured / len(expected_skills))

                        primary_cand = res.primary_skill or selected_names[0]
                        if primary_cand in expected_skills:
                            strict_top1_hits += 1
                        ordered_pod = [primary_cand] + [s for s in selected_names if s != primary_cand]
                        for idx_pod, cand_pod in enumerate(ordered_pod, start=1):
                            if cand_pod in expected_skills:
                                strict_mrr_sum += 1.0 / idx_pod
                                break

                    # Over-dispatch: selected more skills than valid targets matched (extraneous skills dispatched)
                    if any(s not in valid_targets for s in selected_names) and len(selected_names) > len(expected_skills):
                        over_dispatch_count += 1
                elif actual_gate and not selected_names:
                    # Routed but no skills selected
                    routed_queries += 1

                # MRR: Check rank of first relevant skill across candidate scores
                if expected_skills:
                    mrr_count += 1
                    # Candidate ranking: selected skills first, followed by scored candidates in score-descending order
                    scored_candidates = sorted(
                        res.skill_scores.keys(),
                        key=lambda k: res.skill_scores[k].final_score,
                        reverse=True,
                    )
                    ranked_candidates = selected_names + [
                        k for k in scored_candidates if k not in selected_names
                    ]
                    for rank_idx, candidate in enumerate(ranked_candidates, start=1):
                        if candidate in valid_targets:
                            query_mrr = 1.0 / rank_idx
                            mrr_sum += query_mrr
                            break

            query_details.append({
                "prompt": prompt,
                "expected_gate": expected_gate,
                "actual_gate": actual_gate,
                "expected_skills": list(expected_skills),
                "primary_skill": res.primary_skill or (selected_names[0] if selected_names else None),
                "selected_skills": selected_names,
                "precision": round(p_lenient, 3),
                "recall": round(r, 3),
                "mrr": round(query_mrr, 3),
                "latency_ms": round(duration_ms, 3),
            })

        # Aggregation
        gate_accuracy = gate_correct / total_prompts if total_prompts > 0 else 0.0
        false_bypass_rate = (
            false_bypasses / total_expected_gated if total_expected_gated > 0 else 0.0
        )
        false_trigger_rate = (
            false_triggers / total_expected_casual if total_expected_casual > 0 else 0.0
        )
        avg_precision = precision_sum / routed_queries if routed_queries > 0 else 0.0
        avg_strict_precision = strict_precision_sum / routed_queries if routed_queries > 0 else 0.0
        avg_recall = recall_sum / total_expected_gated if total_expected_gated > 0 else 0.0
        avg_strict_recall = strict_recall_sum / mrr_count if mrr_count > 0 else 0.0
        strict_top1_accuracy = strict_top1_hits / mrr_count if mrr_count > 0 else 0.0
        avg_mrr = mrr_sum / mrr_count if mrr_count > 0 else 0.0
        avg_strict_mrr = strict_mrr_sum / mrr_count if mrr_count > 0 else 0.0
        over_dispatch_rate = (
            over_dispatch_count / routed_queries if routed_queries > 0 else 0.0
        )

        savings_vs_naive = (
            ((naive_total_tokens - taxonomy_total_tokens) / naive_total_tokens * 100.0)
            if naive_total_tokens > 0
            else 0.0
        )
        savings_vs_progressive = (
            ((progressive_total_tokens - taxonomy_total_tokens) / progressive_total_tokens * 100.0)
            if progressive_total_tokens > 0
            else 0.0
        )
        prog_vs_naive_pct = (
            ((naive_total_tokens - progressive_total_tokens) / naive_total_tokens * 100.0)
            if naive_total_tokens > 0
            else 0.0
        )
        savings_vs_prog_routed_only = (
            ((progressive_routed_only_tokens - taxonomy_routed_only_tokens) / progressive_routed_only_tokens * 100.0)
            if progressive_routed_only_tokens > 0
            else 0.0
        )
        avg_summary_card_tokens = (
            self.total_catalog_summary_tokens / len(self.indexer.all_skills)
            if self.indexer.all_skills
            else 0.0
        )

        sorted_latencies = sorted(latencies)
        p50 = sorted_latencies[int(len(sorted_latencies) * 0.50)] if sorted_latencies else 0.0
        p95 = sorted_latencies[int(len(sorted_latencies) * 0.95)] if sorted_latencies else 0.0
        p99 = sorted_latencies[min(len(sorted_latencies) - 1, int(len(sorted_latencies) * 0.99))] if sorted_latencies else 0.0
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

        baseline_comparison = {
            "naive_total_tokens": naive_total_tokens,
            "progressive_total_tokens": progressive_total_tokens,
            "progressive_summary_tokens_per_skill_avg": round(avg_summary_card_tokens, 1),
            "progressive_vs_naive_savings_pct": round(prog_vs_naive_pct, 2),
            "taxonomy_body_tokens": taxonomy_body_tokens,
            "taxonomy_level2_recovery_tokens": taxonomy_level2_recovery_tokens,
            "taxonomy_total_tokens": taxonomy_total_tokens,
            "savings_vs_naive_pct": round(savings_vs_naive, 2),
            "savings_vs_progressive_pct": round(savings_vs_progressive, 2),
            "savings_vs_progressive_routed_only_pct": round(savings_vs_prog_routed_only, 2),
        }

        return BenchmarkResult(
            total_prompts=total_prompts,
            gate_accuracy=gate_accuracy,
            false_bypass_rate=false_bypass_rate,
            false_trigger_rate=false_trigger_rate,
            precision_at_k=avg_precision,
            strict_precision_at_k=avg_strict_precision,
            recall_at_k=avg_recall,
            mrr=avg_mrr,
            strict_recall_at_k=avg_strict_recall,
            strict_top1_accuracy=strict_top1_accuracy,
            strict_mrr=avg_strict_mrr,
            over_dispatch_rate=over_dispatch_rate,
            token_savings_pct_vs_naive=savings_vs_naive,
            token_savings_pct_vs_progressive=savings_vs_progressive,
            latency_p50_ms=p50,
            latency_p95_ms=p95,
            latency_p99_ms=p99,
            latency_avg_ms=avg_lat,
            baseline_comparison=baseline_comparison,
            query_details=query_details,
        )
