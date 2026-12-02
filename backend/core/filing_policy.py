"""
filing_policy.py — deterministic scoring + advice for COURT FILINGS (bail petitions,
affidavits, applications, ...).

Why code instead of the model: a filing is written BY the applicant. Its paragraphs are
statements of fact (must be true), undertakings (binding promises to the court) and a
prayer. They are not terms to "negotiate" or "reject", and a model scoring them as if they
were contract clauses produced nonsense that changed on every run (1.0 once, 6.1 another
time, a witness-inducement undertaking flagged as a non-compete). Code gives the same
answer every time for the same text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.legal_duty import is_legal_duty_clause
from core.segmenter import is_template

FILING_DOC_TYPES = {"court_filing"}

# A mistake in a court filing has legal consequences, so the overall score never reads LOW.
FILING_MIN_OVERALL = 4.0

_MOVEMENT = re.compile(
    r"leave (the )?(country|india)|travel abroad|surrender\w* (his |her |the )?passport|"
    r"without (the )?(previous |prior Written )?permission of the court",
    re.IGNORECASE,
)
_OPEN_ENDED = re.compile(r"\b(any|such) other conditions?\b", re.IGNORECASE)
_UNDERTAKING = re.compile(
    r"\bundertak\w*|\bshall not\b|\bwill not\b|\bnot to\b|ready and willing|\bshall (be )?present\b",
    re.IGNORECASE,
)
_FACT = re.compile(r"^\s*(\d{1,3}[.)]\s*)?(that|whereas)\b", re.IGNORECASE)
# An ALL-CAPS lead-in the segmenter glued onto the first paragraph, e.g.
# "MOST RESPECTFULLY SUBMITTED AS UNDER: 1. That the present FIR ..." (case-sensitive on purpose).
_CAPS_LEAD_IN = re.compile(r"^\s*[A-Z][A-Z0-9 ,'()/&.-]{2,80}:\s*")


def _without_lead_in(text: str) -> str:
    return _CAPS_LEAD_IN.sub("", text or "", count=1)


@dataclass(frozen=True)
class FilingJudgement:
    kind: str       # legal_duty | movement | open_ended | undertaking | fact | other
    score: float
    note: str       # shown as the clause's "benchmark comparison" line
    label: str      # short label for the summary


def judge_filing_clause(text: str) -> FilingJudgement:
    if is_legal_duty_clause(text):
        return FilingJudgement(
            "legal_duty", 2.0,
            "Court filing: a duty you already owe by law. Promising it costs you nothing; breaking it would "
            "count against you.",
            "Legal duty (applies regardless)",
        )
    if _MOVEMENT.search(text):
        return FilingJudgement(
            "movement", 5.0,
            "Court filing: a real restriction on your freedom. If granted, you would need the court's "
            "permission to travel abroad.",
            "Travel restriction",
        )
    if _OPEN_ENDED.search(text):
        return FilingJudgement(
            "open_ended", 5.0,
            "Court filing: you agree in advance to conditions that are not yet known. Ask your advocate "
            "what the court is likely to impose.",
            "Open-ended condition",
        )
    if _UNDERTAKING.search(text):
        return FilingJudgement(
            "undertaking", 4.0,
            "Court filing: a binding promise to the court. Once recorded, breaking it can cost you the bail.",
            "Commitment to the court",
        )
    if _FACT.match(text) or _FACT.match(_without_lead_in(text)):
        return FilingJudgement(
            "fact", 2.0,
            "Court filing: a statement of fact. Make sure every word is true and provable; a false "
            "statement to a court has serious consequences.",
            "Statement of fact (verify)",
        )
    return FilingJudgement(
        "other", 1.5,
        "Court filing: heading, caption or formal wording. No obligation on you.",
        "Formal wording",
    )


_COURT_MARKERS = (
    re.compile(r"\bbefore the (hon'?ble )?(high|supreme|district|sessions|magistrate)", re.IGNORECASE),
    re.compile(r"\bin the (hon'?ble )?court of\b", re.IGNORECASE),
    re.compile(r"\bin the matter of\b", re.IGNORECASE),
    re.compile(r"\bmost respectfully (submitted|showeth)|\bhumbly (submitted|prayed)", re.IGNORECASE),
    re.compile(r"\bprayer\b|\bit is (therefore )?(most )?(humbly )?prayed\b", re.IGNORECASE),
    re.compile(r"\b(u/s|under sections?)\s*\d+", re.IGNORECASE),
    re.compile(r"\b(the )?applicant\b.{0,40}\b(accused|petitioner)\b|\bpetitioner\b|\bappellant\b", re.IGNORECASE),
)


def looks_like_court_filing(text: str) -> bool:
    """Deterministic check, so the mode does not depend on what the model decided to call the document."""
    return sum(1 for m in _COURT_MARKERS if m.search(text or "")) >= 3


def is_filing(document_type: str | None) -> bool:
    return (document_type or "").strip().lower() in FILING_DOC_TYPES


def filing_overall(scores: list[float]) -> float:
    """Half the highest clause score, half the average; never below FILING_MIN_OVERALL."""
    if not scores:
        return 1.0
    value = 0.5 * max(scores) + 0.5 * (sum(scores) / len(scores))
    return round(max(FILING_MIN_OVERALL, min(10.0, value)), 1)


def filing_summary(clause_texts: list[str]) -> tuple[str, list[str]]:
    """Deterministic (executive_summary, top_risks) for a court filing."""
    judgements = [judge_filing_clause(t) for t in clause_texts]
    facts = sum(1 for j in judgements if j.kind == "fact")
    commitments = [
        (j, t) for j, t in zip(judgements, clause_texts)
        if j.kind in {"movement", "open_ended", "undertaking"}
    ]
    duties = sum(1 for j in judgements if j.kind == "legal_duty")

    parts = [
        f"This looks like a court filing, so LexGuard reviewed it as one (not as a contract to sign): "
        f"{len(clause_texts)} sections checked.",
        f"{facts} statements of fact must be accurate; {len(commitments)} commitments would bind "
        f"the applicant" + (f", plus {duties} legal duties that apply anyway." if duties else "."),
    ]
    if is_template(" ".join(clause_texts)):
        parts.append("It is a blank template: fill in every blank before use.")
    parts.append("This is a court matter: have a qualified advocate review it before it is filed.")
    summary = " ".join(parts)

    ordered = sorted(commitments, key=lambda jt: -jt[0].score)
    top = []
    for judgement, text in ordered[:5]:
        snippet = re.sub(r"^\s*\d{1,3}[.)]\s*(That\s+)?", "", text, flags=re.IGNORECASE).strip()
        top.append(f"{judgement.label}: {snippet[:110].rstrip()}{'...' if len(snippet) > 110 else ''}")
    return summary, top
