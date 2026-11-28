"""Unit tests for ISS-03: Routing Confidence, Score Margins, and Abstention."""

from pathlib import Path
import pytest
from taxonomy.indexer import SkillIndexer
from taxonomy.resolver import SkillResolver

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "mock_skills"


@pytest.fixture(scope="module")
def resolver():
    idx = SkillIndexer([FIXTURES_DIR])
    idx.scan()
    return SkillResolver(idx, max_skills=3)


def test_high_confidence_resolution(resolver):
    """Clear, strong matches yield high confidence and non-abstention."""
    res = resolver.resolve("Audit this Solidity smart contract for reentrancy and flash loan exploits")
    assert not res.abstained
    assert res.confidence in ("high", "medium")
    assert res.confidence_score > 0.5
    assert len(res.selected_skills) > 0
    assert any(s.name == "smart-contract-auditor" for s in res.selected_skills)
    assert res.abstention_reason is None

    # Check to_dict() serialization
    data = res.to_dict()
    assert "confidence" in data
    assert "confidence_score" in data
    assert "margin" in data
    assert "abstained" in data
    assert "abstention_reason" in data
    assert data["abstained"] is False


def test_gate_bypass_abstention(resolver):
    """Non-engineering prompts bypassed by the gate abstain with a gate_bypassed reason."""
    res = resolver.resolve("What is the recipe for chocolate cake with strawberry frosting?")
    assert res.abstained is True
    assert res.confidence == "none"
    assert len(res.selected_skills) == 0
    assert res.abstention_reason is not None
    assert "gate_bypassed" in res.abstention_reason


def test_low_score_threshold_abstention(resolver):
    """Engineering prompts routed by gate but lacking high relevance scores abstain due to low confidence."""
    # 'optimize detection' triggers gate action verb ('optimize') but only weakly matches description
    # in performance-sre and smart-contract-auditor with scores ~2.6 < 3.0 threshold.
    res = resolver.resolve("optimize detection")
    assert res.abstained is True
    assert res.confidence == "low"
    assert len(res.selected_skills) == 0
    assert res.abstention_reason is not None
    assert "low_confidence" in res.abstention_reason


def test_abstention_bypass_flags(resolver):
    """--allow-low-confidence and --force bypass score-threshold abstention."""
    prompt = "optimize detection"

    # Should abstain normally
    normal_res = resolver.resolve(prompt)
    assert normal_res.abstained is True
    assert len(normal_res.selected_skills) == 0

    # --allow-low-confidence bypasses abstention and returns candidate skills
    bypassed_res = resolver.resolve(prompt, allow_low_confidence=True)
    assert bypassed_res.abstained is False
    assert len(bypassed_res.selected_skills) > 0
    assert bypassed_res.confidence == "low"

    # --force bypasses abstention
    forced_res = resolver.resolve(prompt, force_route=True)
    assert forced_res.abstained is False
    assert len(forced_res.selected_skills) > 0


def test_confidence_margin_calculation(resolver):
    """Margin between top-1 and top-2 candidate is accurately recorded."""
    res = resolver.resolve("optimize detection", allow_low_confidence=True, enable_triad=False)
    assert res.margin >= 0.0
    scores_desc = sorted(res.skill_scores.values(), key=lambda s: s.final_score, reverse=True)
    assert len(scores_desc) >= 2
    expected_margin = round(scores_desc[0].final_score - scores_desc[1].final_score, 2)
    assert abs(res.margin - expected_margin) < 1e-4


def test_triad_partner_scores_recorded_without_keyerror(resolver):
    """Every selected skill (including triad partners) has a valid SkillScore entry."""
    res = resolver.resolve("Audit this Solidity smart contract for reentrancy and flash loan exploits")
    assert len(res.selected_skills) > 0
    for s in res.selected_skills:
        assert s.name in res.skill_scores, f"Selected skill '{s.name}' missing from res.skill_scores"
        sc = res.skill_scores[s.name]
        assert sc.final_score > 0.0


def test_zero_bm25_match_cannot_bypass_abstention_via_taste_and_efficacy_bias(tmp_path):
    """Skills with 0 keyword match must abstain despite maximum +3.0 taste + +1.5 efficacy bias."""
    import time
    from taxonomy.efficacy import EfficacyTracker, SkillEfficacyRecord
    from taxonomy.models import SkillMetadata
    from taxonomy.taste import TasteProfile

    s_dir = tmp_path / "ui-stylist"
    s_dir.mkdir()
    (s_dir / "SKILL.md").write_text(
        "---\nname: ui-stylist\ndescription: Typography spacing and hero layouts\ncategory: ui.marketing\ntags: [typography, hero]\npriority: 90\n---\n",
        encoding="utf-8",
    )
    # Add 7 unrelated dummy skills so N=8 (threshold = 3.0)
    for i in range(7):
        d = tmp_path / f"unrelated-{i}"
        d.mkdir()
        (d / "SKILL.md").write_text(
            f"---\nname: unrelated-{i}\ndescription: Generic helper {i}\ncategory: misc\ntags: [misc{i}]\n---\n",
            encoding="utf-8",
        )

    idx = SkillIndexer([tmp_path])
    idx.scan()
    taste = TasteProfile(preferred_skills={"frontend.visual": "ui-stylist"}, weights={"ui-stylist": 3.0})
    eff = EfficacyTracker(storage_path=tmp_path / "eff.json")
    eff._skills["ui-stylist"] = SkillEfficacyRecord(
        skill_name="ui-stylist",
        evaluated_sessions=20,
        commits_count=20,
        net_score=20.0,
        last_dispatched=time.time(),
    )

    res_obj = SkillResolver(
        idx,
        taste_profile=taste,
        efficacy_tracker=eff,
        enable_efficacy_bias=True,
        enable_triad=False,
    )
    # Action verb triggers gate, zero BM25 tokens match any skill, yet ui-stylist has +4.5 bias
    res = res_obj.resolve("Design an orbital telemetry widget")
    assert res.abstained is True
    assert len(res.selected_skills) == 0


def test_weak_bm25_match_cannot_bypass_abstention_via_bias(tmp_path):
    """Weak single-word description overlap (< 3.0 lexical base) abstains even with +4.5 combined bias."""
    import time
    from taxonomy.efficacy import EfficacyTracker, SkillEfficacyRecord
    from taxonomy.taste import TasteProfile

    eff = EfficacyTracker(storage_path=tmp_path / "eff.json")
    eff._skills["performance-sre"] = SkillEfficacyRecord(
        skill_name="performance-sre",
        evaluated_sessions=25,
        commits_count=25,
        net_score=25.0,
        last_dispatched=time.time(),
    )
    taste = TasteProfile(weights={"performance-sre": 3.0})

    idx = SkillIndexer([FIXTURES_DIR])
    idx.scan()
    res_obj = SkillResolver(
        idx,
        taste_profile=taste,
        efficacy_tracker=eff,
        enable_efficacy_bias=True,
        enable_triad=False,
    )
    # 'optimize detection' weakly hits description (< 3.0 lexical base); +3.0 taste + +1.5 efficacy must NOT override gate
    res = res_obj.resolve("optimize detection")
    assert res.abstained is True
    assert res.confidence == "low"
    assert len(res.selected_skills) == 0
    assert "lexical_base" in (res.abstention_reason or "")


def test_abstention_threshold_scales_with_large_catalog(tmp_path):
    """Abstention threshold scales strictly with catalog size N > 27 to counter rising IDF."""
    from taxonomy.resolver import compute_abstention_threshold

    t27 = compute_abstention_threshold(27)
    t100 = compute_abstention_threshold(100)
    t1000 = compute_abstention_threshold(1000)
    t5000 = compute_abstention_threshold(5000)

    assert t27 == 3.0
    assert t5000 > t1000 > t100 > t27

    # Create a 200-skill catalog where a weak 1-word description hit scores ~3.4–3.9 (> old static 3.0, < scaled 4.10)
    for i in range(199):
        d = tmp_path / f"filler-{i:03d}"
        d.mkdir()
        extra = " calibration" if i < 10 else ""
        (d / "SKILL.md").write_text(
            f"---\nname: filler-{i:03d}\ndescription: Standard module utility {i} for enterprise workflows{extra} across teams\ncategory: misc\ntags: [mod{i}]\n---\n",
            encoding="utf-8",
        )
    target = tmp_path / "target-weak"
    target.mkdir()
    (target / "SKILL.md").write_text(
        "---\nname: target-weak\ndescription: Handles configuration alignment calibration routines across enterprise pipelines\ncategory: config\ntags: [yaml, toml]\npriority: 20\n---\n",
        encoding="utf-8",
    )

    idx = SkillIndexer([tmp_path])
    idx.scan()
    res_obj = SkillResolver(idx, enable_triad=False)
    # Weak 1-word description overlap at N=200 scores > 3.0 (old static threshold) yet < scaled threshold 4.10 -> abstains
    res = res_obj.resolve("optimize calibration")
    assert res.abstained is True
    assert res.confidence == "low"
    assert res.skill_scores["target-weak"].base_score >= 3.0
    assert res.skill_scores["target-weak"].base_score < t100 or res.skill_scores["target-weak"].base_score < compute_abstention_threshold(200)


def test_efficacy_decay_applied_once():
    """Verify 30-day half-life decay is applied exactly once on final bias."""
    from taxonomy.efficacy import SkillEfficacyRecord

    now = 1_700_000_000.0
    rec = SkillEfficacyRecord(
        skill_name="tested-skill",
        evaluated_sessions=16,
        commits_count=16,
        net_score=16.0,
        last_dispatched=now,
    )
    fresh = rec.compute_bias(max_bias=1.5, half_life_days=30.0, current_time=now)
    at_30d = rec.compute_bias(max_bias=1.5, half_life_days=30.0, current_time=now + 30.0 * 86400.0)
    assert fresh > 1.0
    # Applied once => at_30d should be ~0.5 * fresh (not 0.25 * fresh)
    ratio = at_30d / fresh
    assert 0.45 <= ratio <= 0.55, f"Expected single 0.5x decay at 30 days, got ratio={ratio:.3f}"


def test_avoided_high_lexical_skill_cannot_unlock_abstention_for_weak_biased_skill():
    """An avoided skill with high lexical base score must not lend its lexical score to a weak biased skill."""
    from taxonomy.taste import TasteProfile

    # Avoid 'fastapi-pro' (which strongly matches 'fastapi') while boosting 'performance-sre' (+3.0),
    # which only has a weak 1-word description hit ('detection' < 3.0).
    taste = TasteProfile(
        avoid_skills=["fastapi-pro"],
        weights={"performance-sre": 3.0},
    )
    idx = SkillIndexer([FIXTURES_DIR])
    idx.scan()
    res_obj = SkillResolver(idx, taste_profile=taste, enable_triad=False)
    res = res_obj.resolve("optimize fastapi detection")
    assert res.abstained is True
    assert res.confidence == "low"
    assert len(res.selected_skills) == 0
