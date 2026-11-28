from __future__ import annotations

import json
from pathlib import Path

from taxonomy.benchmark import BenchmarkRunner
from taxonomy.taste import clear_taste_cache
from taxonomy.telemetry import telemetry


REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
MAIN_DATASET = BENCHMARKS_DIR / "labeled_routing_dataset.json"
MAIN_CATALOG = BENCHMARKS_DIR / "catalog"
ND_DATASET = BENCHMARKS_DIR / "near_duplicate_dataset.json"
ND_CATALOG = BENCHMARKS_DIR / "near_duplicate_catalog"


def test_benchmark_hermetic_against_taste_efficacy_and_telemetry(tmp_path: Path, monkeypatch) -> None:
    clear_taste_cache()
    ws_dir = tmp_path / "poisoned_ws"
    (ws_dir / ".git").mkdir(parents=True)
    (ws_dir / ".taxonomy").mkdir(parents=True)
    (ws_dir / ".taxonomy" / "taste.json").write_text(
        json.dumps({
            "version": 1,
            "preferred_skills": {"frontend.visual": "solidity-developer"},
            "weights": {"solidity-developer": 3.0},
            "avoid_skills": ["fastapi-pro"],
        }),
        encoding="utf-8",
    )

    monkeypatch.chdir(ws_dir)
    clean_runner = BenchmarkRunner(dataset_path=MAIN_DATASET, catalog_path=MAIN_CATALOG, max_skills=3, enable_triad=False)
    stats_before = telemetry.get_stats()
    res_poisoned = clean_runner.run()
    stats_after = telemetry.get_stats()

    # Running BenchmarkRunner must not increment global telemetry counters
    assert stats_after["total_queries"] == stats_before["total_queries"]
    assert stats_after["routed"] == stats_before["routed"]
    assert stats_after["bypassed"] == stats_before["bypassed"]

    monkeypatch.chdir(REPO_ROOT)
    baseline_runner = BenchmarkRunner(dataset_path=MAIN_DATASET, catalog_path=MAIN_CATALOG, max_skills=3, enable_triad=False)
    res_baseline = baseline_runner.run()

    assert res_poisoned.strict_top1_accuracy == res_baseline.strict_top1_accuracy
    assert res_poisoned.strict_precision_at_k == res_baseline.strict_precision_at_k
    assert res_poisoned.baseline_comparison["taxonomy_total_tokens"] == res_baseline.baseline_comparison["taxonomy_total_tokens"]


def test_benchmark_includes_level2_recovery_cards_in_token_accounting() -> None:
    runner = BenchmarkRunner(dataset_path=MAIN_DATASET, catalog_path=MAIN_CATALOG, max_skills=3, enable_triad=False)
    res = runner.run()
    bc = res.baseline_comparison

    assert bc["taxonomy_level2_recovery_tokens"] > 0
    assert bc["taxonomy_body_tokens"] > 0
    assert bc["taxonomy_total_tokens"] == bc["taxonomy_body_tokens"] + bc["taxonomy_level2_recovery_tokens"]
    assert bc["progressive_summary_tokens_per_skill_avg"] > 0
    assert bc["progressive_vs_naive_savings_pct"] > 0.0
    assert bc["savings_vs_progressive_routed_only_pct"] > 0.0
    assert bc["savings_vs_progressive_pct"] >= 65.0

    no_l2_runner = BenchmarkRunner(
        dataset_path=MAIN_DATASET,
        catalog_path=MAIN_CATALOG,
        max_skills=3,
        enable_triad=False,
        include_level2_recovery_cards=False,
    )
    res_no_l2 = no_l2_runner.run()
    assert res_no_l2.baseline_comparison["taxonomy_level2_recovery_tokens"] == 0
    assert bc["taxonomy_total_tokens"] > res_no_l2.baseline_comparison["taxonomy_total_tokens"]


def test_expanded_negative_set_has_at_least_50_negatives_and_low_false_triggers() -> None:
    dataset = json.loads(MAIN_DATASET.read_text(encoding="utf-8"))
    negatives = [item for item in dataset if not item.get("expected_gate", True)]
    assert len(negatives) >= 50, f"Expected >= 50 negative prompts, got {len(negatives)}"
    assert len(dataset) >= 160

    runner = BenchmarkRunner(dataset_path=MAIN_DATASET, catalog_path=MAIN_CATALOG, max_skills=3, enable_triad=False)
    res = runner.run()
    assert res.false_trigger_rate <= 0.05, f"False trigger rate {res.false_trigger_rate:.2%} exceeded 5%"


def test_near_duplicate_stress_suite() -> None:
    assert ND_DATASET.is_file()
    assert ND_CATALOG.is_dir()
    runner = BenchmarkRunner(dataset_path=ND_DATASET, catalog_path=ND_CATALOG, max_skills=3, enable_triad=False)
    res = runner.run()

    assert res.total_prompts >= 24
    assert res.gate_accuracy >= 0.90, f"Near-duplicate gate accuracy {res.gate_accuracy:.2%} < 90%"
    assert res.false_trigger_rate <= 0.05, f"Near-duplicate false trigger rate {res.false_trigger_rate:.2%} > 5%"
    assert res.strict_top1_accuracy >= 0.75, f"Near-duplicate Strict Top-1 {res.strict_top1_accuracy:.2%} < 75%"
    assert res.strict_recall_at_k >= 0.85, f"Near-duplicate Strict Recall@K {res.strict_recall_at_k:.2%} < 85%"
