"""
test_determinism.py — the same document must always give the same analysis.

Regression for: the same bail-petition PDF analysed twice gave "1.0 LOW RISK, 0 clauses,
You are good to go!" once and "6.1 MEDIUM" another time, because the model chose which
clauses exist and sometimes chose none.

ALL tests are mocked — zero API calls.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.extractor import ExtractorAgent
from core import cache
from core.segmenter import count_blanks, is_template, segment_document, select_segments
from core.type_check import validate_clause_type

PETITION = """BEFORE THE HIGH COURT AT __________________________________

IN THE MATTER OF:
STATE
VS
_____________________
(FIR Number: _________)

APPLICATION U/S 438 CRPC FOR GRANT OF ANTICIPATORY BAIL ON BEHALF OF THE ACCUSED

MOST RESPECTFULLY SUBMITTED AS UNDER:

1. That the present FIR has been registered on false and bogus facts. The facts stated in the FIR are
fabricated, concocted and without any basis.

2. That the police has falsely implicated the applicant in the present case, the applicant is a respectable
citizen of the society and is not involved in any criminal case.

3. That the applicant undertakes to present himself before the police/court as and when directed.

4. That the applicant undertakes that he will not, directly or indirectly make any inducement, threat or
promise to any person acquainted with the facts of the case so as to dissuade him from disclosing such
facts to the Court or to any police officer.

5. That the applicant shall not leave India without the previous permission of the Court.

PRAYER
It is therefore prayed that the court may direct the release the applicant on bail in the event of his arrest
by the police.

APPLICANT

THROUGH

COUNSEL
"""

WITNESS = "That the applicant undertakes that he will not, directly or indirectly make any inducement, threat or promise to any person acquainted with the facts of the case so as to dissuade him from disclosing such facts."
TRAVEL = "That the applicant shall not leave India without the previous permission of the Court."


class TestSegmenter:
    def test_every_numbered_paragraph_becomes_a_segment(self):
        segs = segment_document(PETITION)
        joined = "\n".join(s.text for s in segs)
        for n in range(1, 6):
            assert f"{n}. That the" in joined
        assert len(segs) >= 5

    def test_same_text_gives_same_segments(self):
        assert segment_document(PETITION) == segment_document(PETITION)

    def test_ids_are_sequential(self):
        ids = [s.clause_id for s in segment_document(PETITION)]
        assert ids == [f"clause_{i:03d}" for i in range(1, len(ids) + 1)]

    def test_headings_and_signature_do_not_stand_alone(self):
        segs = segment_document(PETITION)
        assert not any(s.text.strip() in {"PRAYER", "APPLICANT", "THROUGH", "COUNSEL"} for s in segs)

    def test_long_document_selection_is_deterministic_and_capped(self):
        text = "\n\n".join(f"{i}. The Contractor shall pay fee number {i} within thirty days of invoice." for i in range(1, 60))
        a = select_segments(segment_document(text))
        b = select_segments(segment_document(text))
        assert a == b
        assert len(a) == 20
        assert [s.clause_id for s in a][0] == "clause_001"

    def test_template_detected(self):
        assert is_template(PETITION)
        assert count_blanks(PETITION) >= 3

    def test_filled_document_is_not_template(self):
        assert not is_template("Employee agrees not to compete for 2 years within 50 miles of Dallas.")


class TestTypeCheck:
    def test_witness_clause_is_not_non_compete(self):
        assert validate_clause_type("non_compete", WITNESS) == "general"

    def test_travel_restriction_is_not_auto_renewal(self):
        assert validate_clause_type("auto_renewal", TRAVEL) == "general"

    def test_real_non_compete_kept(self):
        assert validate_clause_type("non_compete", "Employee shall not compete with the Company for 2 years.") == "non_compete"

    def test_real_auto_renewal_kept(self):
        assert validate_clause_type("auto_renewal", "This agreement renews automatically each year.") == "auto_renewal"

    def test_payment_not_fooled_by_substrings(self):
        assert validate_clause_type("payment", "He thanked the others for the current situation.") == "general"

    def test_unchecked_types_untouched(self):
        assert validate_clause_type("general", "anything") == "general"


def _client_returning(*responses):
    c = MagicMock()
    c.generate_json = AsyncMock(side_effect=list(responses))
    return c


def _run(agent, text):
    return asyncio.get_event_loop().run_until_complete(agent.run(text))


class TestSegmentedExtractor:
    def test_all_segments_are_covered_even_if_model_skips_some(self):
        segs = segment_document(PETITION)
        # the model labels only the first segment
        reply = {"document_type": "court_filing", "labels": [{"clause_id": "clause_001", "clause_type": "general"}]}
        out = _run(ExtractorAgent(_client_returning(reply)), PETITION)
        assert len(out.clauses) == len(segs)

    def test_empty_model_answer_never_gives_zero_clauses(self):
        # first answer empty, retry empty too -> still one clause per segment
        out = _run(ExtractorAgent(_client_returning({"labels": []}, {"labels": []})), PETITION)
        assert out.total_clauses == len(segment_document(PETITION)) > 0

    def test_retry_recovers_a_good_second_answer(self):
        segs = segment_document(PETITION)
        good = {"document_type": "court_filing", "labels": [{"clause_id": s.clause_id, "clause_type": "general"} for s in segs]}
        out = _run(ExtractorAgent(_client_returning({"labels": []}, good)), PETITION)
        assert out.document_type == "court_filing"

    def test_clause_count_does_not_depend_on_model_output(self):
        segs = segment_document(PETITION)
        full = {"labels": [{"clause_id": s.clause_id, "clause_type": "general"} for s in segs]}
        a = _run(ExtractorAgent(_client_returning(full)), PETITION)
        b = _run(ExtractorAgent(_client_returning({"labels": full["labels"][:2]})), PETITION)
        assert a.total_clauses == b.total_clauses

    def test_model_cannot_force_witness_clause_into_non_compete(self):
        segs = segment_document(PETITION)
        witness = next(s for s in segs if "inducement" in s.text)
        reply = {"labels": [{"clause_id": witness.clause_id, "clause_type": "non_compete"}]}
        out = _run(ExtractorAgent(_client_returning(reply)), PETITION)
        got = next(c for c in out.clauses if c.clause_id == witness.clause_id)
        assert got.clause_type.value == "general"

    def test_original_text_comes_from_the_document_not_the_model(self):
        segs = segment_document(PETITION)
        reply = {"labels": [{"clause_id": segs[3].clause_id, "clause_type": "general", "original_text": "MADE UP"}]}
        out = _run(ExtractorAgent(_client_returning(reply)), PETITION)
        assert all("MADE UP" not in c.original_text for c in out.clauses)

    def test_unknown_type_from_model_becomes_general(self):
        segs = segment_document(PETITION)
        reply = {"labels": [{"clause_id": segs[3].clause_id, "clause_type": "witchcraft"}]}
        out = _run(ExtractorAgent(_client_returning(reply)), PETITION)
        assert out.clauses[3].clause_type.value == "general"


class TestLegacyExtractorNeverEmpty:
    BLOB = "The parties agree that the Contractor will deliver the work and the Client will pay on time. " * 4

    def test_zero_clauses_twice_falls_back_to_deterministic_clauses(self):
        out = _run(ExtractorAgent(_client_returning({"clauses": []}, {"clauses": []})), self.BLOB)
        assert out.total_clauses > 0


class TestAnalysisCache:
    GOOD = {"report": {"clauses": [{"clause_id": "clause_001"}]}, "filename": "a.pdf"}
    EMPTY = {"report": {"clauses": []}, "filename": "a.pdf"}

    def test_roundtrip(self):
        key = cache.make_key(b"file-bytes")
        assert cache.put_cached(key, self.GOOD, "text")
        resp, text = cache.get_cached(key)
        assert resp["filename"] == "a.pdf" and text == "text"

    def test_miss_returns_none(self):
        assert cache.get_cached(cache.make_key(b"never seen")) is None

    def test_zero_clause_result_is_never_cached(self):
        key = cache.make_key(b"bad")
        assert cache.put_cached(key, self.EMPTY, "text") is False
        assert cache.get_cached(key) is None

    def test_key_changes_with_content_and_version(self, monkeypatch):
        assert cache.make_key(b"a") != cache.make_key(b"b")
        before = cache.make_key(b"a")
        monkeypatch.setattr(cache, "PIPELINE_VERSION", "other")
        assert cache.make_key(b"a") != before


class TestAnalyzeEndpointCache:
    def _post(self, client, data: bytes, **params):
        from tests.test_api import _make_fake_response  # reuse the fake full response

        with patch("core.graph.run_pipeline", new_callable=AsyncMock) as pipeline:
            pipeline.return_value = _make_fake_response("c.pdf")
            r = client.post("/analyze", params=params, files={"file": ("c.pdf", data, "application/pdf")})
        return r, pipeline

    def test_second_upload_of_same_file_skips_the_pipeline(self):
        from tests.test_api import client, make_pdf

        pdf = make_pdf("Cache test clause one.")
        r1, p1 = self._post(client, pdf)
        r2, p2 = self._post(client, pdf)
        assert r1.status_code == r2.status_code == 200
        assert p1.call_count == 1
        assert p2.call_count == 0
        assert r2.json()["served_from_cache"] is True
        assert r1.json()["report"] == r2.json()["report"]
        assert r2.json()["analysis_id"] != r1.json()["analysis_id"]  # own history row, chat-able

    def test_refresh_bypasses_the_cache(self):
        from tests.test_api import client, make_pdf

        pdf = make_pdf("Cache refresh clause.")
        self._post(client, pdf)
        _, p2 = self._post(client, pdf, refresh="true")
        assert p2.call_count == 1
