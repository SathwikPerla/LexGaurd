"""
type_check.py — deterministic sanity check on the clause_type the LLM chose.

The model sometimes forces a paragraph into the nearest contract label (a witness-
inducement undertaking became `non_compete`; "shall not leave India" became
`auto_renewal`). A label is only kept if the text contains at least one word that
genuinely belongs to that topic; otherwise it is downgraded to `general`.
Types not listed here are left alone.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_REQUIRED: dict[str, re.Pattern[str]] = {
    "non_compete": re.compile(
        r"compet\w*|solicit\w*|rival|restrictive covenant|work for|employ\w*|engage in .{0,30}business",
        re.IGNORECASE,
    ),
    "auto_renewal": re.compile(
        r"renew\w*|auto\w*|evergreen|extend\w*|successive|rollover|roll over|expire\w*",
        re.IGNORECASE,
    ),
    "arbitration": re.compile(r"arbitrat\w*|mediat\w*|tribunal|dispute resolution", re.IGNORECASE),
    "ip_transfer": re.compile(
        r"intellectual|invention\w*|copyright\w*|patent\w*|trademark\w*|work product|"
        r"work made for hire|proprietary|ownership|assign\w*|licen[cs]e\w*",
        re.IGNORECASE,
    ),
    "indemnification": re.compile(r"indemnif\w*|hold harmless|defend", re.IGNORECASE),
    "liability": re.compile(r"liab\w*|damages|negligen\w*|consequential|responsib\w*", re.IGNORECASE),
    "governing_law": re.compile(
        r"govern\w*|jurisdiction|laws? of|venue|courts? of|applicable law", re.IGNORECASE
    ),
    "confidentiality": re.compile(r"confidential\w*|non-?disclosure|secret|proprietary", re.IGNORECASE),
    "payment": re.compile(
        r"pay\w*|fees?\b|invoice\w*|compensat\w*|salary|rent\b|rental|price|charges?\b|refund\w*|rs\b|inr\b|usd\b",
        re.IGNORECASE,
    ),
    "data_collection": re.compile(r"data|collect\w*|information|cookies?|track\w*", re.IGNORECASE),
    "privacy": re.compile(r"privacy|personal|data|information|share\w*", re.IGNORECASE),
    "termination": re.compile(
        r"terminat\w*|cancel\w*|end(s|ing)? (of )?th(e|is)|expir\w*|notice|resign\w*", re.IGNORECASE
    ),
}


_CURRENCY = re.compile(r"[$₹€£]")


def _supported(clause_type: str, pattern: re.Pattern[str], text: str) -> bool:
    # Word-start anchored: "rs" must not match inside "others", "rent" inside "current".
    anchored = re.compile(r"\b(?:" + pattern.pattern + r")", pattern.flags)
    if anchored.search(text):
        return True
    return clause_type == "payment" and bool(_CURRENCY.search(text))


def validate_clause_type(clause_type: str, text: str) -> str:
    """Return `clause_type` if the text supports it, else 'general'."""
    pattern = _REQUIRED.get(clause_type)
    if pattern is None or _supported(clause_type, pattern, text or ""):
        return clause_type
    logger.info(
        "Clause type not supported by text; downgraded to general",
        extra={"claimed_type": clause_type, "text_preview": (text or "")[:80]},
    )
    return "general"
