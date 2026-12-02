"""
Model-independent scoring: the model answers factor questions, code computes the score.
Same answers -> same score, whichever model produced them.
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from agents.risk_analyzer import RiskAnalyzerAgent
from core.filing_policy import judge_filing_clause
from core.risk_rubric import normalize_factors, overall_score, score_clause
from core.segmenter import segment_document, select_segments
from models.schemas import ClauseType, ExtractedClause, ExtractorOutput, RiskLevel
from tests.test_determinism import PETITION

HARSH_NON_COMPETE = {
    "burden": "reader", "one_sided": True, "money_exposure": "none",
    "rights_waived": ["future_work"], "unilateral_change": False, "hard_to_exit": False,
    "scope": "extreme", "market": "extreme",
}
NEUTRAL = {
    "burden": "none", "one_sided": False, "money_exposure": "none", "rights_waived": [],
    "unilateral_change": False, "hard_to_exit": False, "scope": "none", "market": "standard",
}


class TestScoreClause:
    def test_harsh_non_compete_is_red_and_predatory(self):
        r = score_clause("non_compete", HARSH_NON_COMPETE)
        assert r.score >= 7.0
        assert r.is_predatory

    def test_boilerplate_is_green(self):
        r = score_clause("general", NEUTRAL)
        assert r.score < 4.0
        assert not r.is_predatory

    def test_uncapped_one_sided_indemnity_is_red(self):
        r = score_clause("indemnification", {
            "burden": "reader", "one_sided": True, "money_exposure": "uncapped", "market": "stricter",
        })
        assert r.score >= 7.0

    def test_mutual_standard_confidentiality_is_green(self):
        r = score_clause("confidentiality", {"burden": "both", "market": "standard", "scope": "narrow"})
        assert r.score < 4.0

    def test_same_answers_same_score(self):
        assert score_clause("non_compete", HARSH_NON_COMPETE) == score_clause("non_compete", dict(HARSH_NON_COMPETE))

    def test_score_is_clamped(self):
        everything = {**HARSH_NON_COMPETE, "money_exposure": "uncapped", "unilateral_change": True,
                      "hard_to_exit": True, "rights_waived": list(("court_access", "class_action", "refund"))}
        assert score_clause("non_compete", everything, is_ambiguous=True).score == 10.0
        assert score_clause("general", {"burden": "none", "market": "standard"}).score >= 1.0

    def test_standard_clause_without_red_flags_is_always_low(self):
        r = score_clause("ip_transfer", {"burden": "reader", "scope": "broad", "market": "standard"})
        assert r.score < 4.0

    def test_standard_clause_can_never_be_high(self):
        r = score_clause("ip_transfer", {"burden": "reader", "one_sided": True,
                                         "rights_waived": ["ip_ownership"], "market": "standard"})
        assert 4.0 <= r.score < 7.0

    def test_only_extreme_reaches_ten(self):
        flags = {**HARSH_NON_COMPETE, "money_exposure": "uncapped"}
        assert score_clause("non_compete", {**flags, "market": "stricter"}).score < 10.0
        assert score_clause("non_compete", {**flags, "market": "extreme"}).score == 10.0

    def test_breakdown_explains_every_point(self):
        r = score_clause("non_compete", HARSH_NON_COMPETE)
        assert any("base" in line for line in r.breakdown)
        assert any("one-sided" in line for line in r.breakdown)


class TestNormalize:
    def test_garbage_becomes_neutral(self):
        f = normalize_factors({"burden": "???", "market": "very bad", "rights_waived": ["nonsense"], "one_sided": "maybe"})
        assert f["burden"] == "both" and f["market"] == "standard"
        assert f["rights_waived"] == [] and f["one_sided"] is False

    def test_synonyms_for_reader(self):
        assert normalize_factors({"burden": "signer"})["burden"] == "reader"

    def test_non_dict(self):
        assert normalize_factors(None)["market"] == "standard"


class TestOverall:
    def test_one_bad_clause_is_not_averaged_away(self):
        assert overall_score([9.0] + [1.5] * 15) >= 5.0

    def test_all_green_stays_low(self):
        assert overall_score([1.5, 2.0, 1.0]) < 4.0

    def test_empty(self):
        assert overall_score([]) == 1.0


def _extractor_output() -> ExtractorOutput:
    return ExtractorOutput(
        document_type="freelance_contract",
        total_clauses=2,
        clauses=[
            ExtractedClause(clause_id="clause_001", clause_type=ClauseType.NON_COMPETE,
                            original_text="Contractor shall not work for any competitor worldwide for 24 months."),
            ExtractedClause(clause_id="clause_002", clause_type=ClauseType.GOVERNING_LAW,
                            original_text="This Agreement is governed by the laws of California."),
        ],
    )


class TestAgent2UsesRubric:
    def _run(self, response):
        client = MagicMock()
        client.generate_json = AsyncMock(return_value=response)
        return asyncio.run(RiskAnalyzerAgent(client).run(_extractor_output()))

    def test_model_score_is_ignored_when_factors_given(self):
        response = {"clauses": [
            {"clause_id": "clause_001", "severity_score": 2.0, "risk_level": "GREEN",
             "risk_category": "employment", "factors": HARSH_NON_COMPETE,
             "benchmark_comparison": "Norm is 6-12 months; this is 24 months worldwide."},
            {"clause_id": "clause_002", "severity_score": 9.0, "risk_level": "RED",
             "risk_category": "compliance", "factors": NEUTRAL, "benchmark_comparison": "Standard."},
        ]}
        result = self._run(response)
        by_id = {c.clause_id: c for c in result.clauses}
        assert by_id["clause_001"].risk_level == RiskLevel.RED
        assert by_id["clause_001"].is_predatory
        assert by_id["clause_002"].risk_level == RiskLevel.GREEN
        assert result.overall_score == overall_score([c.severity_score for c in result.clauses])

    def test_two_models_same_answers_same_report(self):
        """Different 'models' (different free-text, different raw scores) + same factor answers -> same scores."""
        a = {"clauses": [
            {"clause_id": "clause_001", "severity_score": 6.0, "factors": HARSH_NON_COMPETE, "benchmark_comparison": "A"},
            {"clause_id": "clause_002", "severity_score": 3.0, "factors": NEUTRAL, "benchmark_comparison": "A"},
        ]}
        b = {"clauses": [
            {"clause_id": "clause_001", "severity_score": 9.5, "factors": HARSH_NON_COMPETE, "benchmark_comparison": "B"},
            {"clause_id": "clause_002", "severity_score": 1.0, "factors": NEUTRAL, "benchmark_comparison": "B"},
        ]}
        ra, rb = self._run(a), self._run(b)
        assert [c.severity_score for c in ra.clauses] == [c.severity_score for c in rb.clauses]
        assert ra.overall_score == rb.overall_score


class TestFilingLeadIn:
    def test_first_paragraph_after_caps_lead_in_is_a_fact(self):
        segs = select_segments(segment_document(PETITION))
        first = next(s for s in segs if "registered on false and bogus facts" in s.text)
        assert first.text.startswith("MOST RESPECTFULLY")
        assert judge_filing_clause(first.text).kind == "fact"

    def test_caption_is_still_formal_wording(self):
        assert judge_filing_clause("BEFORE THE HIGH COURT AT ______ IN THE MATTER OF: STATE VS ____").kind == "other"
