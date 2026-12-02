"""
risk_rubric.py — model-independent risk scoring for contract-style clauses.

Why: asking a model for "a severity score from 1 to 10" makes the score depend on the
model. Opus, Sonnet and Groq's gpt-oss each have their own idea of what a "7" is, so the
same clause got different scores depending on which API key was live.

Instead the model answers a fixed set of factual, multiple-choice questions about each
clause (who carries the burden? is the money exposure capped? which rights are given up?
how does it compare to market practice?). Different models agree on those answers far
more often than on a raw number. Python then turns the answers into the score with the
fixed table below, so the scoring rule itself never changes with the model.

Every point in the table is visible here, so a score can always be explained line by line.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Starting point per clause type: how much is normally at stake in a clause of this kind.
TYPE_BASE: dict[str, float] = {
    "non_compete": 4.0,
    "ip_transfer": 4.0,
    "indemnification": 4.0,
    "liability": 3.5,
    "arbitration": 3.5,
    "auto_renewal": 3.0,
    "data_collection": 3.0,
    "privacy": 3.0,
    "termination": 3.0,
    "payment": 2.5,
    "confidentiality": 2.5,
    "governing_law": 2.0,
    "general": 1.5,
}

BURDEN_POINTS = {"reader": 1.5, "both": 0.0, "other_party": -1.0, "none": -1.5}
MONEY_POINTS = {"none": 0.0, "capped": 0.5, "uncapped": 2.0}
SCOPE_POINTS = {"none": 0.0, "narrow": 0.0, "broad": 1.0, "extreme": 2.0}
MARKET_POINTS = {"standard": -1.0, "stricter": 0.5, "extreme": 1.5}

RIGHTS = (
    "court_access",        # must arbitrate / cannot sue in court
    "class_action",        # cannot join a class or collective action
    "jury_trial",
    "ip_ownership",        # gives away ownership of work, ideas or inventions
    "future_work",         # limits who the reader may work for or do business with later
    "data_control",        # personal data may be shared, sold or kept without real control
    "termination_right",   # reader cannot end the deal, or only with a penalty
    "refund",
    "moral_rights",
)
RIGHT_POINTS_EACH = 1.0
RIGHT_POINTS_MAX = 2.5

ONE_SIDED_POINTS = 1.5
UNILATERAL_CHANGE_POINTS = 1.5
HARD_EXIT_POINTS = 1.0
AMBIGUOUS_POINTS = 0.5

# Ceilings set by the market answer (see score_clause).
STANDARD_CLEAN_CAP = 3.5      # normal practice, no red flags -> always LOW
STANDARD_WITH_FLAGS_CAP = 5.5  # normal practice but e.g. one-sided -> at most MEDIUM
STRICTER_CAP = 8.5             # tougher than usual -> can be HIGH, not maximal

WORST_CLAUSE_PULL = 0.35  # how far the document score moves towards its worst clause

# Factor defaults when the model leaves one out: the neutral answer, so a missing
# answer never adds risk on its own.
_DEFAULTS: dict[str, Any] = {
    "burden": "both",
    "one_sided": False,
    "money_exposure": "none",
    "rights_waived": [],
    "unilateral_change": False,
    "hard_to_exit": False,
    "scope": "none",
    "market": "standard",
}


@dataclass(frozen=True)
class RubricResult:
    score: float
    is_predatory: bool
    breakdown: list[str] = field(default_factory=list)  # "+1.5 reader carries the burden", ...


def _pick(value: Any, allowed: dict[str, float], default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_").replace("-", "_")
    return text if text in allowed else default


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "yes", "1"}


def normalize_factors(raw: Any) -> dict[str, Any]:
    """Coerce whatever the model returned into the fixed factor vocabulary."""
    raw = raw if isinstance(raw, dict) else {}
    rights_in = raw.get("rights_waived") or []
    if isinstance(rights_in, str):
        rights_in = [rights_in]
    rights = sorted(
        {str(r).strip().lower().replace(" ", "_") for r in rights_in if isinstance(r, str)} & set(RIGHTS)
    )
    burden = str(raw.get("burden", "")).strip().lower().replace(" ", "_")
    if burden in {"signer", "you", "applicant", "user", "employee", "contractor"}:
        burden = "reader"
    return {
        "burden": burden if burden in BURDEN_POINTS else _DEFAULTS["burden"],
        "one_sided": _flag(raw.get("one_sided", False)),
        "money_exposure": _pick(raw.get("money_exposure"), MONEY_POINTS, "none"),
        "rights_waived": rights,
        "unilateral_change": _flag(raw.get("unilateral_change", False)),
        "hard_to_exit": _flag(raw.get("hard_to_exit", False)),
        "scope": _pick(raw.get("scope"), SCOPE_POINTS, "none"),
        "market": _pick(raw.get("market"), MARKET_POINTS, "standard"),
    }


def score_clause(clause_type: str, factors: Any, is_ambiguous: bool = False) -> RubricResult:
    """Deterministic score (1.0–10.0) from the clause type and the model's factor answers."""
    f = normalize_factors(factors)
    base = TYPE_BASE.get(clause_type, TYPE_BASE["general"])
    score = base
    notes = [f"{base:+.1f} base for a {clause_type.replace('_', ' ')} clause"]

    def add(points: float, why: str) -> None:
        nonlocal score
        if points:
            score += points
            notes.append(f"{points:+.1f} {why}")

    add(BURDEN_POINTS[f["burden"]], f"burden falls on: {f['burden'].replace('_', ' ')}")
    if f["one_sided"]:
        add(ONE_SIDED_POINTS, "one-sided (not mutual)")
    add(MONEY_POINTS[f["money_exposure"]], f"money exposure: {f['money_exposure']}")
    if f["rights_waived"]:
        pts = min(RIGHT_POINTS_MAX, RIGHT_POINTS_EACH * len(f["rights_waived"]))
        add(pts, "gives up: " + ", ".join(r.replace("_", " ") for r in f["rights_waived"]))
    if f["unilateral_change"]:
        add(UNILATERAL_CHANGE_POINTS, "other side can change it alone")
    if f["hard_to_exit"]:
        add(HARD_EXIT_POINTS, "hard to get out of")
    add(SCOPE_POINTS[f["scope"]], f"scope/duration: {f['scope']}")
    add(MARKET_POINTS[f["market"]], f"compared with market practice: {f['market']}")
    if is_ambiguous:
        add(AMBIGUOUS_POINTS, "vague wording")

    # The market comparison decides how high a clause can go. A clause the model itself calls
    # normal practice cannot be HIGH; with no red flags at all it stays LOW. Only "stricter"
    # or "extreme" clauses can reach the top band. This also stops small wording-level answer
    # changes on fair clauses from moving them across bands.
    red_flags = (
        f["one_sided"] or f["rights_waived"] or f["money_exposure"] == "uncapped"
        or f["unilateral_change"] or f["hard_to_exit"]
    )
    cap = 10.0
    if f["market"] == "standard":
        cap = STANDARD_WITH_FLAGS_CAP if red_flags else STANDARD_CLEAN_CAP
    elif f["market"] == "stricter":
        cap = STRICTER_CAP
    if score > cap:
        notes.append(f"capped at {cap:.1f} (market: {f['market']})")
        score = cap

    final = round(max(1.0, min(10.0, score)), 1)
    predatory = f["market"] == "extreme" and (f["one_sided"] or f["burden"] == "reader")
    return RubricResult(final, predatory, notes)


def overall_score(scores: list[float]) -> float:
    """
    Document score: the risk-weighted average (RED x2, YELLOW x1, GREEN x0.5), pulled
    35% of the way towards the worst clause.

    - One terrible clause can't be averaged away: a 9/10 clause among fifteen harmless
      ones still gives MEDIUM (~5).
    - One borderline MEDIUM clause in an otherwise fair contract does not tip the whole
      document into MEDIUM (that made a fair contract flip between 3.5 and 4.1).
    """
    if not scores:
        return 1.0
    weights = [2.0 if s >= 7.0 else 1.0 if s >= 4.0 else 0.5 for s in scores]
    weighted = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
    value = weighted + WORST_CLAUSE_PULL * (max(scores) - weighted)
    return round(max(1.0, min(10.0, value)), 1)
