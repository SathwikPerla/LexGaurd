"""
risk_analyzer.py — Agent 2: Risk Analyzer.

Receives ExtractorOutput from Agent 1, returns RiskAnalyzerOutput.

Responsibilities:
  - Score each clause 1–10 on severity
  - Classify each clause as RED / YELLOW / GREEN
  - Identify risk category (financial, privacy, employment, IP, compliance, etc.)
  - Compare each clause against standard benchmarks using semantic similarity
  - Flag whether a clause is predatory vs industry-standard
  - Compute an overall contract risk score

Design decisions:
  - GeminiClient and EmbeddingsStore are injected — never instantiated inside this class
  - Benchmark comparison runs for every clause before calling Gemini, so the prompt
    includes concrete comparison context ("similar standard clause is X, yours is Y")
    This makes Gemini's scoring more grounded and defensible to judges
  - If EmbeddingsStore is None (e.g. no credentials yet), benchmark context is skipped
    gracefully — agent still works, just without semantic comparison
  - response_mime_type="application/json" enforced via generate_json
  - Pydantic validates all output — callers always get RiskAnalyzerOutput or an exception
  - risk_label is always computed from severity_score by Pydantic — never trusted from Gemini

Accessibility guarantee:
  - Every clause in output has risk_level + severity_score + risk_label together
  - Enforced by RiskScoredClause.compute_risk_label model_validator

Common failure points:
  - Gemini scores a clause outside 1–10 range → Pydantic rejects it (ge=1.0, le=10.0)
  - Gemini uses wrong risk_category string → coerced to "general" with a warning
  - Empty extractor output → returns empty RiskAnalyzerOutput gracefully
  - Benchmark query fails → logged and skipped, not fatal
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from pydantic import ValidationError

from core.embeddings import EmbeddingsStore
from core.gemini_client import LLMCallError, LLMParseError, LLMClient
from models.schemas import (
    ExtractorOutput,
    RiskAnalyzerOutput,
    RiskCategory,
)

# Backward-compat aliases
GeminiClient = LLMClient
GeminiCallError = LLMCallError
GeminiParseError = LLMParseError

from core.filing_policy import filing_overall, is_filing, judge_filing_clause
from core.legal_duty import is_legal_duty_clause
from core.risk_rubric import normalize_factors, overall_score, score_clause

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# System prompt — Agent 2 persona and output specification
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT: str = """You are Agent 2 of LexGuard, a legal risk assessor. You receive clauses that were already split out of a document and labelled. For each clause you answer a fixed set of FACTUAL questions. You do NOT give a numeric score: LexGuard's code computes the score from your answers with a fixed public rubric, so that the same clause gets the same score whichever AI model is running. Your job is to answer each question accurately and literally from the clause text.

WHO "THE READER" IS
The reader is the person who uploaded the document and would be bound by it: the person signing, the user accepting terms, the employee, the freelancer, the tenant. "The other party" is whoever drafted or benefits from the clause (employer, client, company, landlord, platform).

OUTPUT: ONLY valid JSON, no markdown, no code fences, no commentary.
{
  "clauses": [
    {
      "clause_id": "<exactly as given>",
      "risk_category": "<financial | privacy | employment | intellectual_property | compliance | termination | arbitration | liability | data_collection | auto_renewal | general>",
      "factors": {
        "burden": "<reader | both | other_party | none>",
        "one_sided": <true | false>,
        "money_exposure": "<none | capped | uncapped>",
        "rights_waived": [<zero or more of: "court_access", "class_action", "jury_trial", "ip_ownership", "future_work", "data_control", "termination_right", "refund", "moral_rights">],
        "unilateral_change": <true | false>,
        "hard_to_exit": <true | false>,
        "scope": "<none | narrow | broad | extreme>",
        "market": "<standard | stricter | extreme>"
      },
      "benchmark_comparison": "<one sentence, max 160 characters>"
    }
  ]
}

HOW TO ANSWER EACH FACTOR (answer from the words of the clause, not from what such clauses usually say):
- burden: who ends up worse off or carrying the risk because of this clause.
  reader = the reader must do, pay, give up or bear something, OR the other side's duty to the reader is delayed, weakened, made optional or discretionary (e.g. "Client may withhold payment at its discretion", "payment within 120 days", "Company may suspend the service at any time").
  other_party = only the other side carries a real, firm obligation in the reader's favour (e.g. "Client shall pay each invoice within 30 days").
  both = genuinely mutual. none = definitions, headings, purely informational text.
- one_sided: true if the clause binds or burdens one side and the matching duty for the other side is missing (e.g. only the reader indemnifies, only the company may terminate). false if it is mutual or neutral. The basic exchange of the deal is NOT one-sided: the reader delivering the work, the client paying for it, or the client receiving the paid deliverable.
- money_exposure: can this clause make the reader pay money (damages, fees, penalties, indemnity, refunds withheld)?
  none = no money at stake for the reader. capped = an amount, cap or formula limits it. uncapped = no limit stated, or "any and all" losses/costs.
- rights_waived: list only rights the TEXT takes away or restricts. court_access = must arbitrate / cannot sue. class_action = no class or collective action. jury_trial = jury waiver. ip_ownership = the reader loses rights BEYOND the paid deliverable: inventions or ideas unrelated to the work, work made on personal time, pre-existing tools, or ownership passing before payment. Transferring the finished deliverable the client pays for is NOT ip_ownership. future_work = limits who the reader can work for, compete with or solicit later. data_control = personal data may be shared, sold, kept indefinitely or used beyond the service. termination_right = reader cannot end the agreement, or only with a penalty. refund = no refunds. moral_rights = waiver of attribution/integrity rights. Empty list if none.
- unilateral_change: true if the other party may, by itself and without the reader's agreement, change prices, terms or scope, or decide whether it performs at all ("at its sole discretion", "for any reason", "as Client deems").
- hard_to_exit: true if leaving requires a long notice period (more than 30 days), a fee, a narrow cancellation window, or if the term renews automatically.
- scope: how far the clause reaches in time, place or subject.
  none = no duration/territory/breadth element. narrow = limited and specific (e.g. 6 months, one city, named clients). broad = wide but common (e.g. 12 months, one country, "similar services"). extreme = unusually wide (e.g. 2+ years for a non-compete, worldwide, "any business", perpetual, "all inventions whether or not related").
- market: compared with what is normal for THIS kind of document and clause.
  standard = what you would expect in a fair, typical version. stricter = tougher on the reader than usual but seen in practice. extreme = far outside normal practice, the kind of term a lawyer would strike.

RULES
1. Return exactly one entry per clause_id you were given. Never skip, merge or invent clauses.
2. Do not copy the clause text back. Only the fields above.
3. If the clause is a heading, a definition, a signature block, a statement of fact or boilerplate with no effect on the reader: burden "none", one_sided false, money_exposure "none", rights_waived [], scope "none", market "standard".
4. A clause that only restates a duty the reader already owes by law (do not alter evidence, do not influence witnesses, do not bribe, obey the law, do not obstruct justice): burden "none", market "standard", no rights waived. Promising to obey the law costs nothing.
5. Mutual clauses (both sides get the same right or duty) are never one_sided.
6. Answer "stricter" or "extreme" for market only when you can name the normal practice it departs from in benchmark_comparison.
7. benchmark_comparison: state the concrete norm and how this clause compares, with numbers when the clause has them. Good: "Freelance non-competes are rarely enforced beyond 6–12 months; this one runs 24 months worldwide." Bad: "This clause is somewhat risky." If the clause is standard, say what makes it standard.
8. Do not let the document's tone, length or the presence of other harsh clauses change your answer for this clause. Judge each clause on its own words.
9. risk_category: the area the risk falls in. Use "general" when none fits."""


# ─────────────────────────────────────────────────────────────────────────────
# Valid risk category strings — for coercion of Gemini output
# ─────────────────────────────────────────────────────────────────────────────

_VALID_RISK_CATEGORIES: frozenset[str] = frozenset(v.value for v in RiskCategory)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 2 — Risk Analyzer
# ─────────────────────────────────────────────────────────────────────────────


class RiskAnalyzerAgent:
    """
    Agent 2: Scores and classifies each clause for risk.

    Args:
        client:     GeminiClient (injected — tests pass a fake)
        embeddings: EmbeddingsStore for benchmark comparison (optional — if None,
                    benchmark context is skipped but agent still runs)
    """

    def __init__(
        self,
        client: GeminiClient,
        embeddings: Optional[EmbeddingsStore] = None,
    ) -> None:
        self._client = client
        self._embeddings = embeddings

    async def _get_benchmark_context(
        self, clause_text: str, clause_type: str
    ) -> str:
        """
        Query ChromaDB for similar benchmarks and format as context for Gemini.

        Returns empty string if embeddings unavailable or query fails.
        """
        if self._embeddings is None:
            return ""

        try:
            similar = await self._embeddings.find_similar(
                clause_text=clause_text,
                clause_type=clause_type,
                n_results=2,
            )
        except Exception as exc:
            logger.warning(
                "Benchmark query failed — proceeding without context",
                extra={"error": str(exc)},
            )
            return ""

        if not similar:
            return ""

        lines = []
        for b in similar:
            predatory = "PREDATORY" if b["is_predatory"] else "INDUSTRY STANDARD"
            lines.append(
                f"  - [{predatory}, {b['risk_level']}, score={b['severity_score']}] "
                f"{b['text'][:120]}... — {b['notes']}"
            )

        return "BENCHMARK CONTEXT (similar clauses from legal database):\n" + "\n".join(lines)

    def _build_user_prompt(
        self,
        extractor_output: ExtractorOutput,
        benchmark_contexts: dict[str, str],
    ) -> str:
        """Build the user prompt with all clauses and their benchmark contexts."""
        clauses_text = []
        for clause in extractor_output.clauses:
            ctx = benchmark_contexts.get(clause.clause_id, "")
            entry = (
                f"CLAUSE {clause.clause_id} [{clause.clause_type.value}]:\n"
                f"  Text: {clause.original_text}\n"
                f"  Ambiguous: {clause.is_ambiguous}"
            )
            if clause.ambiguity_note:
                entry += f" — {clause.ambiguity_note}"
            if ctx:
                entry += f"\n  {ctx}"
            clauses_text.append(entry)

        clauses_block = "\n\n".join(clauses_text)

        return (
            f"Document type: '{extractor_output.document_type}'. "
            f"Answer the factor questions for each of these {len(extractor_output.clauses)} clauses, "
            f"from the point of view of the reader (the person who would be bound).\n\n"
            f"{clauses_block}\n\n"
            f"Return the JSON object with exactly {len(extractor_output.clauses)} entries in \"clauses\"."
        )

    def _coerce_clause(self, raw: dict[str, Any], idx: int) -> dict[str, Any]:
        """
        Coerce Gemini output fields to valid values before Pydantic validation.

        Handles:
          - severity_score out of range → clamped to 1.0–10.0
          - risk_level not in {RED, YELLOW, GREEN} → derived from severity_score
          - risk_category not in valid set → defaults to 'general'
          - Missing fields → sensible defaults
        """
        # Model-independent path: the model answered the rubric questions, code computes
        # the score (core/risk_rubric.py). A model-supplied severity_score is ignored then.
        from_rubric = isinstance(raw.get("factors"), dict)
        if from_rubric:
            rubric = score_clause(
                str(raw.get("clause_type", "general")),
                raw["factors"],
                is_ambiguous=bool(raw.get("is_ambiguous", False)),
            )
            raw["severity_score"] = rubric.score
            raw["is_predatory"] = rubric.is_predatory
            raw["risk_level"] = None  # re-derived from the score below
            raw["factors"] = normalize_factors(raw["factors"])

        # Clamp severity_score
        try:
            score = float(raw.get("severity_score", 5.0))
        except (TypeError, ValueError):
            score = 5.0
        score = max(1.0, min(10.0, score))
        # Legal-duty clauses (do not alter evidence / influence witnesses, ...) are
        # standard, not a risk: deterministic override of whatever the model scored.
        if is_legal_duty_clause(raw.get("original_text")):
            score = min(score, 2.0)
            raw["risk_level"] = "GREEN"
            raw["is_predatory"] = False
        raw["severity_score"] = score

        # Derive risk_level from score if missing or invalid
        valid_levels = {"RED", "YELLOW", "GREEN"}
        level = str(raw.get("risk_level") or "").upper()
        if from_rubric or level not in valid_levels:
            if not from_rubric:
                logger.warning(
                    "Model returned invalid risk_level — derived from score",
                    extra={"clause_id": raw.get("clause_id"), "score": score},
                )
            if score >= 7.0:
                level = "RED"
            elif score >= 4.0:
                level = "YELLOW"
            else:
                level = "GREEN"
        raw["risk_level"] = level

        # risk_label is always computed by Pydantic — but must be a valid string here
        label_map = {"RED": "HIGH", "YELLOW": "MEDIUM", "GREEN": "LOW"}
        raw["risk_label"] = label_map[level]

        # Coerce risk_category
        category = str(raw.get("risk_category", "general")).lower().replace(" ", "_").replace("-", "_")
        if category not in _VALID_RISK_CATEGORIES:
            logger.warning(
                "Gemini returned invalid risk_category — defaulting to 'general'",
                extra={"clause_id": raw.get("clause_id"), "received": category},
            )
            category = "general"
        raw["risk_category"] = category

        # Ensure benchmark_comparison is always a non-empty string
        if not raw.get("benchmark_comparison", "").strip():
            raw["benchmark_comparison"] = "No benchmark comparison available for this clause type."

        # Defaults for fields that must come from Agent 1 input
        raw.setdefault("is_ambiguous", False)
        raw.setdefault("ambiguity_note", None)
        raw.setdefault("contradicts_clause_ids", [])
        raw.setdefault("is_predatory", False)

        return raw

    def _parse_response(
        self,
        raw: Any,
        extractor_output: ExtractorOutput,
    ) -> RiskAnalyzerOutput:
        """
        Validate Gemini's response dict into a RiskAnalyzerOutput.

        Falls back to marking all clauses as YELLOW/5.0 if Gemini returns
        a structurally valid but incomplete response — ensures output is never
        missing clauses from the input.

        Raises:
            ValueError: If response is not a dict/list.
            ValidationError: If a clause fails Pydantic constraints after coercion.
        """
        if isinstance(raw, list):
            raw = {
                "document_type": extractor_output.document_type,
                "overall_score": 5.0,
                "red_count": 0,
                "yellow_count": 0,
                "green_count": 0,
                "clauses": raw,
            }

        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict from Gemini (Agent 2), got {type(raw).__name__}")

        raw.setdefault("document_type", extractor_output.document_type)
        raw.setdefault("overall_score", 5.0)
        raw.setdefault("red_count", 0)
        raw.setdefault("yellow_count", 0)
        raw.setdefault("green_count", 0)

        # Clamp overall_score
        try:
            overall = float(raw["overall_score"])
            raw["overall_score"] = max(1.0, min(10.0, overall))
        except (ValueError, TypeError):
            raw["overall_score"] = 5.0

        # Build a lookup of input clauses so we can fill in missing fields
        input_lookup: dict[str, Any] = {
            c.clause_id: c for c in extractor_output.clauses
        }

        coerced_clauses = []
        output_ids: set[str] = set()

        for idx, clause in enumerate(raw.get("clauses", [])):
            if not isinstance(clause, dict):
                logger.warning("Non-dict clause in Gemini output — skipping", extra={"idx": idx})
                continue

            clause_id = clause.get("clause_id", f"clause_{idx + 1:03d}")
            output_ids.add(clause_id)

            # Re-inject Agent 1 fields that must not change
            if clause_id in input_lookup:
                src = input_lookup[clause_id]
                clause["clause_id"] = src.clause_id
                clause["clause_type"] = src.clause_type.value
                clause["original_text"] = src.original_text
                clause["is_ambiguous"] = src.is_ambiguous
                clause["ambiguity_note"] = src.ambiguity_note
                clause["contradicts_clause_ids"] = src.contradicts_clause_ids

            coerced_clauses.append(self._coerce_clause(clause, idx))

        # Safety net: if Agent 2 dropped any clauses from Agent 1's output, add them back
        for cid, input_clause in input_lookup.items():
            if cid not in output_ids:
                logger.warning(
                    "Agent 2 dropped a clause — re-adding with default score",
                    extra={"clause_id": cid},
                )
                fallback = {
                    "clause_id": input_clause.clause_id,
                    "clause_type": input_clause.clause_type.value,
                    "original_text": input_clause.original_text,
                    "is_ambiguous": input_clause.is_ambiguous,
                    "ambiguity_note": input_clause.ambiguity_note,
                    "contradicts_clause_ids": input_clause.contradicts_clause_ids,
                    "severity_score": 5.0,
                    "risk_level": "YELLOW",
                    "risk_label": "MEDIUM",
                    "risk_category": "general",
                    "benchmark_comparison": "Unable to assess — clause not scored by agent.",
                    "is_predatory": False,
                }
                coerced_clauses.append(fallback)

        raw["clauses"] = coerced_clauses

        # When scores came from the rubric, the document score comes from code too.
        if any(isinstance(c.get("factors"), dict) for c in coerced_clauses):
            raw["overall_score"] = overall_score([c["severity_score"] for c in coerced_clauses])

        try:
            return RiskAnalyzerOutput(**raw)
        except ValidationError as exc:
            logger.error(
                "Pydantic validation failed for RiskAnalyzerOutput",
                extra={"errors": exc.errors()},
            )
            raise

    def _run_filing(self, extractor_output: ExtractorOutput) -> RiskAnalyzerOutput:
        """Court filings are scored by rules (core/filing_policy.py): no LLM call, same result every run."""
        logger.info(
            "Agent 2 scoring court filing by rules (no LLM call)",
            extra={"clause_count": len(extractor_output.clauses)},
        )
        scored = []
        for c in extractor_output.clauses:
            j = judge_filing_clause(c.original_text)
            level = "RED" if j.score >= 7.0 else "YELLOW" if j.score >= 4.0 else "GREEN"
            scored.append(
                {
                    "clause_id": c.clause_id,
                    "severity_score": j.score,
                    "risk_level": level,
                    "risk_category": "compliance",
                    "benchmark_comparison": j.note,
                    "is_predatory": False,
                }
            )
        raw = {
            "document_type": extractor_output.document_type,
            "overall_score": filing_overall([s["severity_score"] for s in scored]),
            "clauses": scored,
        }
        return self._parse_response(raw, extractor_output)

    async def run(self, extractor_output: ExtractorOutput) -> RiskAnalyzerOutput:
        """
        Run Agent 2 on the output from Agent 1.

        Args:
            extractor_output: Validated output from ExtractorAgent.

        Returns:
            RiskAnalyzerOutput — every clause scored, classified, and benchmarked.

        Raises:
            GeminiCallError:  API failed after retries.
            GeminiParseError: Gemini returned non-JSON.
            ValidationError:  Output failed Pydantic constraints after coercion.
        """
        if not extractor_output.clauses:
            logger.warning("Agent 2 received empty clause list — returning empty output")
            return RiskAnalyzerOutput(
                clauses=[],
                overall_score=1.0,
                red_count=0,
                yellow_count=0,
                green_count=0,
                document_type=extractor_output.document_type,
            )

        if is_filing(extractor_output.document_type):
            return self._run_filing(extractor_output)

        logger.info(
            "Agent 2 (Risk Analyzer) starting",
            extra={"clause_count": len(extractor_output.clauses)},
        )

        # Gather benchmark context for all clauses in parallel-ish (sequential is safe)
        benchmark_contexts: dict[str, str] = {}
        for clause in extractor_output.clauses:
            ctx = await self._get_benchmark_context(
                clause_text=clause.original_text,
                clause_type=clause.clause_type.value,
            )
            benchmark_contexts[clause.clause_id] = ctx

        user_prompt = self._build_user_prompt(extractor_output, benchmark_contexts)

        raw_response = await self._client.generate_json(
            user_prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_tokens=600 + 200 * len(extractor_output.clauses),  # ~1 factor block per clause
        )

        logger.info(
            "Agent 2 Gemini response received",
            extra={
                "type": type(raw_response).__name__,
                "clause_count": len(raw_response.get("clauses", [])) if isinstance(raw_response, dict) else "?",
            },
        )

        result = self._parse_response(raw_response, extractor_output)

        logger.info(
            "Agent 2 complete",
            extra={
                "overall_score": result.overall_score,
                "red": result.red_count,
                "yellow": result.yellow_count,
                "green": result.green_count,
            },
        )

        return result
