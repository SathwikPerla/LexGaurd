"""
segmenter.py — split a document into numbered segments BEFORE any LLM sees it.

Why: when the LLM decides which clauses exist, the clause count and the overall
score change from run to run (one run found 5 clauses, another found 0). Here Python
decides what the paragraphs are; the LLM only labels them. Same text in -> same
segments out, every time.

Also holds the deterministic "is this a blank template?" check.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Segments longer than this are truncated for the prompt / report (verbatim start kept).
MAX_SEGMENT_CHARS = 500
# Fragments shorter than this are merged into a neighbour instead of standing alone.
_MIN_SEGMENT_CHARS = 40
# Above this many segments we keep only the highest-scoring ones (deterministically).
MAX_SEGMENTS = 20
# Below this many segments the document is treated as one blob (legacy LLM path).
MIN_SEGMENTS_FOR_SEGMENTED_MODE = 3

_NUMBERED_START = re.compile(
    r"^\s*(?:\d{1,3}[.)]\s|\d{1,2}\.\d{1,2}[.)]?\s|\(\d{1,3}\)\s|\([a-z]\)\s|"
    r"(?:section|article|clause)\s+\d+)",
    re.IGNORECASE,
)

# Words that make a segment more worth keeping when we must drop some (long contracts).
_RISK_HINTS = re.compile(
    r"\b(indemnif\w*|liab\w*|terminat\w*|non-?compete|arbitrat\w*|assign\w*|intellectual|"
    r"confidential\w*|penalt\w*|damages|waive\w*|renew\w*|exclusiv\w*|govern\w*|pay\w*|"
    r"fee\w*|undertak\w*|shall not|must not|forfeit\w*|data|privacy|warrant\w*)\b",
    re.IGNORECASE,
)

_BLANK_RUN = re.compile(r"_{4,}|\[\s*\]|\[[^\]\n]{1,30}\]|<[A-Za-z _]{2,30}>|\.{6,}")


@dataclass(frozen=True)
class Segment:
    clause_id: str
    text: str  # full verbatim text (whitespace-normalised)


def _is_heading(block: str) -> bool:
    flat = " ".join(block.split())
    if len(flat) > 70:
        return False
    letters = [c for c in flat if c.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper_ratio > 0.8 and not flat.endswith(".")


def _split_blocks(text: str) -> list[str]:
    """Blocks = blank-line separated chunks, further split where a numbered item starts."""
    blocks: list[str] = []
    for chunk in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        current: list[str] = []
        for line in chunk.split("\n"):
            if current and _NUMBERED_START.match(line):
                blocks.append(" ".join(" ".join(current).split()))
                current = []
            if line.strip():
                current.append(line.strip())
        if current:
            blocks.append(" ".join(" ".join(current).split()))
    return [b for b in blocks if b]


def segment_document(text: str) -> list[Segment]:
    """
    Split into stable segments (all of them, in document order, no cap).

    Headings and tiny fragments are merged forward into the next block (or backward
    at the end), so "PRAYER" travels with its paragraph and "COUNSEL" with the sign-off.
    """
    blocks = _split_blocks(text)
    merged: list[str] = []
    carry = ""
    for block in blocks:
        if carry:
            block = f"{carry} {block}"
            carry = ""
        if _is_heading(block) or len(block) < _MIN_SEGMENT_CHARS:
            carry = block
            continue
        merged.append(block)
    if carry:
        if merged:
            merged[-1] = f"{merged[-1]} {carry}"
        else:
            merged.append(carry)
    return [Segment(f"clause_{i:03d}", m) for i, m in enumerate(merged, start=1)]


def _score(segment: Segment) -> int:
    score = len(_RISK_HINTS.findall(segment.text))
    if _NUMBERED_START.match(segment.text):
        score += 1
    return score


def select_segments(segments: list[Segment], limit: int = MAX_SEGMENTS) -> list[Segment]:
    """Keep at most `limit` segments. Deterministic: highest score wins, ties -> earlier."""
    if len(segments) <= limit:
        return segments
    ranked = sorted(range(len(segments)), key=lambda i: (-_score(segments[i]), i))
    keep = sorted(ranked[:limit])
    # Renumber so ids stay sequential for the downstream agents.
    return [Segment(f"clause_{n:03d}", segments[i].text) for n, i in enumerate(keep, start=1)]


def truncate(text: str, limit: int = MAX_SEGMENT_CHARS) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def count_blanks(text: str) -> int:
    """Number of fill-in blanks (______, [ ], <name>) in the document."""
    return len(_BLANK_RUN.findall(text or ""))


def is_template(text: str) -> bool:
    """True when the document is a blank form/template rather than a filled-in one."""
    return count_blanks(text) >= 3
