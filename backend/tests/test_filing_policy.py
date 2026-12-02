"""
test_filing_policy.py — court filings are scored and advised by rules, never "negotiated".

Regression for the bail-petition run where facts and court conditions got NEGOTIATE/REJECT,
the witness undertaking was a RED non-compete, and the score changed on every run.

ALL tests are mocked — zero API calls.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.extractor import ExtractorAgent
from agents.negotiator import NegotiatorAgent
from agents.reasoner import ReasonerAgent
from agents.risk_analyzer import RiskAnalyzerAgent
from core.filing_policy import (
    FILING_MIN_OVERALL,
    filing_overall,
    filing_summary,
    is_filing,
    judge_filing_clause,
    looks_like_court_filing,
)
from core.legal_duty import is_legal_duty_clause
from core.segmenter import segment_document
from tests.test_determinism import PETITION

FACT = "1. That the present FIR has been registered on false and bogus facts."
WITNESS = ("8. That the applicant undertakes that he will not, directly or indirectly make any inducement, threat or "
           "promise to any person acquainted with the facts of the case so as to dissuade him from disclosing such "
           "facts to the Court or to any police officer.")
TAMPER = "9. That the applicant further undertakes not to tamper with the evidence or the witnesses in any manner."
TRAVEL = "10. That the applicant shall not leave India without the previous permission of the Court."
OPEN = "11. That the applicant is ready and willing to accept any other conditions as may be imposed by the Court."
PRESENT = "7. That the applicant undertakes to present himself before the police/court as and when directed."


class TestJudgement:
    def test_bail_witness_wording_is_a_legal_duty(self):
        assert is_legal_duty_clause(WITNESS)
        assert judge_filing_clause(WITNESS).kind == "legal_duty"

    def test_tampering_is_a_legal_duty(self):
        assert judge_filing_clause(TAMPER).kind == "legal_duty"

    def test_travel_is_a_restriction(self):
        j = judge_filing_clause(TRAVEL)
        assert j.kind == "movement" and j.score >= 4.0

    def test_open_ended_condition_flagged(self):
        assert judge_filing_clause(OPEN).kind == "open_ended"

    def test_present_before_court_is_a_commitment(self):
        assert judge_filing_clause(PRESENT).kind == "undertaking"

    def test_statement_of_fact_must_be_verified_not_negotiated(self):
        j = judge_filing_clause(FACT)
        assert j.kind == "fact" and j.score < 4.0 and "true" in j.note.lower()

    def test_every_judgement_carries_an_explanation(self):
        for text in (FACT, WITNESS, TRAVEL, OPEN, PRESENT, "PRAYER It is prayed that bail be granted."):
            assert judge_filing_clause(text).note.strip()

    def test_same_text_same_judgement(self):
        assert judge_filing_clause(TRAVEL) == judge_filing_clause(TRAVEL)


class TestOverall:
    def test_never_reads_low_for_a_filing(self):
        assert filing_overall([1.5, 2.0, 2.0]) == FILING_MIN_OVERALL

    def test_deterministic(self):
        assert filing_overall([2.0, 5.0, 4.0]) == filing_overall([2.0, 5.0, 4.0])

    def test_empty(self):
        assert filing_overall([]) == 1.0


class TestDetection:
    def test_petition_recognised(self):
        assert looks_like_court_filing(PETITION)

    def test_ordinary_contract_is_not_a_filing(self):
        contract = ("This Agreement is governed by the courts of Delaware. The Contractor shall pay the Client "
                    "a fee. In the event of a dispute the parties shall arbitrate.")
        assert not looks_like_court_filing(contract)

    def test_is_filing(self):
        assert is_filing("court_filing") and not is_filing("freelance_contract") and not is_filing(None)


def _extractor_says_other(petition: str):
    segs = segment_document(petition)
    reply = {"document_type": "other", "labels": [{"clause_id": s.clause_id, "clause_type": "general"} for s in segs]}
    client = MagicMock()
    client.generate_json = AsyncMock(return_value=reply)
    return asyncio.get_event_loop().run_until_complete(ExtractorAgent(client).run(petition))


class TestEndToEndFilingMode:
    def test_rules_override_model_document_kind(self):
        assert _extractor_says_other(PETITION).document_type == "court_filing"

    def test_agent2_and_agent4_make_no_llm_call_and_never_negotiate(self):
        extracted = _extractor_says_other(PETITION)

        risk_client = MagicMock()
        risk_client.generate_json = AsyncMock(side_effect=AssertionError("Agent 2 must not call the LLM for a filing"))
        risk = asyncio.get_event_loop().run_until_complete(RiskAnalyzerAgent(risk_client, None).run(extracted))

        reasoner_client = MagicMock()
        reasoner_client.generate_json = AsyncMock(return_value={"executive_summary": "x", "clause_explanations": []})
        reasoned = asyncio.get_event_loop().run_until_complete(ReasonerAgent(reasoner_client).run(risk))

        negotiator_client = MagicMock()
        negotiator_client.generate_json = AsyncMock(side_effect=AssertionError("Agent 4 must not call the LLM for a filing"))
        final = asyncio.get_event_loop().run_until_complete(NegotiatorAgent(negotiator_client).run(reasoned))

        assert final.clauses, "a filing must never come out with zero clauses"
        assert all(c.recommended_action.value == "accept" for c in final.clauses)
        assert all(c.alternative_wording is None for c in final.clauses)
        assert final.overall_score >= FILING_MIN_OVERALL
        assert "advocate" in final.executive_summary.lower()
        assert "before signing" not in final.executive_summary.lower()

        # the witness undertaking is LOW, not a RED "non-compete"
        witness = next(c for c in final.clauses if "inducement" in c.original_text)
        assert witness.risk_level.value == "GREEN" and witness.clause_type.value == "general"
        # every clause explains what it commits the reader to
        assert all(c.benchmark_comparison.strip() for c in final.clauses)

    def test_same_input_same_report(self):
        def once():
            extracted = _extractor_says_other(PETITION)
            risk = asyncio.get_event_loop().run_until_complete(
                RiskAnalyzerAgent(MagicMock(), None).run(extracted)
            )
            return risk.overall_score, [(c.clause_id, c.severity_score) for c in risk.clauses]

        assert once() == once()


class TestSummary:
    def test_summary_mentions_template_and_advocate(self):
        summary, top = filing_summary(["BEFORE THE HIGH COURT AT ______ IN THE MATTER OF ______ (FIR ______)", FACT, TRAVEL])
        assert "template" in summary.lower() and "advocate" in summary.lower()
        assert any("Travel" in t for t in top)
