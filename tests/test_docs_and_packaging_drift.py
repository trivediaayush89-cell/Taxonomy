from __future__ import annotations

import argparse
import re
from pathlib import Path

import taxonomy.cli as cli_mod
from taxonomy.benchmark import BenchmarkRunner
from taxonomy.resolver import compute_abstention_threshold, compute_dynamic_budget
from taxonomy.security import MAX_REQUEST_BYTES


REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
INDEX_HTML_PATH = REPO_ROOT / "src" / "taxonomy" / "web" / "index.html"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _extract_readme_metric_pct(readme_text: str, label: str) -> float:
    pattern = re.compile(rf"\|\s*\*\*{re.escape(label)}\*\*\s*\|\s*\*\*([0-9]+(?:\.[0-9]+)?)%")
    m = pattern.search(readme_text)
    assert m is not None, f"Could not find metric row '**{label}**' in README.md"
    return float(m.group(1))


def test_no_proprietary_font_assets_or_itf_license_in_package() -> None:
    pkg_dir = REPO_ROOT / "src" / "taxonomy"
    font_files = [
        p for p in pkg_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".woff", ".woff2", ".ttf", ".otf")
    ]
    assert font_files == [], f"Unexpected font binaries in package: {font_files}"
    assert not (pkg_dir / "web" / "fonts").exists()

    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    assert "web/fonts" not in pyproject_text

    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")
    for text, label in ((html_text, "index.html"), (readme_text, "README.md")):
        low = text.lower()
        assert "satoshi" not in low, f"Proprietary 'Satoshi' font reference found in {label}"
        assert "fontshare" not in low, f"Fontshare reference found in {label}"
        assert "itf free font license" not in low, f"ITF FFL notice found in {label}"
        assert "data:font/woff2" not in low, f"Embedded base64 woff2 font found in {label}"


def test_readme_cli_subcommands_match_argparse(monkeypatch) -> None:
    captured_parsers: list[argparse.ArgumentParser] = []
    orig_parse_args = argparse.ArgumentParser.parse_args

    def _capture_parse(self, args=None, namespace=None):
        captured_parsers.append(self)
        raise StopIteration("stop after parser build")

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse)
    try:
        cli_mod.main()
    except StopIteration:
        pass

    assert captured_parsers, "CLI main() did not invoke ArgumentParser.parse_args"
    root_parser = captured_parsers[0]
    registered: set[str] = set()
    for action in root_parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            registered.update(action.choices.keys())

    assert len(registered) >= 18
    readme_text = README_PATH.read_text(encoding="utf-8")
    assert f"**{len(registered)} subcommands**" in readme_text
    for cmd_name in sorted(registered):
        assert f"| `{cmd_name}` |" in readme_text, f"CLI subcommand '{cmd_name}' missing from README.md table"


def test_readme_code_snippet_and_constants_match_code() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")

    # Python API snippet must use real ResolutionResult attribute 'skill_scores', never '.scores['
    assert "result.skill_scores[skill.name].final_score" in readme_text
    assert "result.scores[" not in readme_text

    # Dependency honesty: must reflect pyyaml in pyproject.toml and never claim zero-dependency
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8").lower()
    assert "pyyaml" in pyproject_text
    assert "pyyaml" in readme_text.lower()
    assert "zero-dependency" not in readme_text.lower()
    assert "zero dependencies" not in readme_text.lower()

    # Architectural constants match code
    assert compute_dynamic_budget(27) == 3
    assert compute_dynamic_budget(100) == 5
    assert "up to 5 at 100+ skills" in readme_text
    assert compute_abstention_threshold(27) == 3.0
    assert "min_confidence_threshold = 3.00" in readme_text
    assert MAX_REQUEST_BYTES == 256 * 1024
    assert "256 KB" in readme_text


def test_readme_benchmark_numbers_match_live_runner() -> None:
    runner = BenchmarkRunner(
        dataset_path=REPO_ROOT / "benchmarks" / "labeled_routing_dataset.json",
        catalog_path=REPO_ROOT / "benchmarks" / "catalog",
        max_skills=3,
        enable_triad=False,
    )
    res = runner.run()
    readme_text = README_PATH.read_text(encoding="utf-8")

    assert f"**{res.total_prompts}" in readme_text
    expected_pairs = [
        ("Strict Top-1 Accuracy", res.strict_top1_accuracy * 100.0),
        ("Strict Precision@K", res.strict_precision_at_k * 100.0),
        ("Strict Recall@K", res.strict_recall_at_k * 100.0),
        ("Over-Dispatch Rate", res.over_dispatch_rate * 100.0),
        ("Net Token Savings vs. Progressive (All Prompts)", res.token_savings_pct_vs_progressive),
        (
            "Net Token Savings vs. Progressive (Routed Only)",
            res.baseline_comparison["savings_vs_progressive_routed_only_pct"],
        ),
        ("Net Token Savings vs. Naive All-Skills", res.token_savings_pct_vs_naive),
    ]
    for label, live_pct in expected_pairs:
        doc_pct = _extract_readme_metric_pct(readme_text, label)
        assert abs(doc_pct - live_pct) <= 0.15, (
            f"README drift for '{label}': README has {doc_pct:.2f}%, live benchmark is {live_pct:.2f}%"
        )
