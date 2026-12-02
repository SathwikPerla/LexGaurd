"""
cache.py — reuse the finished analysis when the exact same file is uploaded again.

Saves free-tier LLM quota and guarantees a repeat upload shows an identical report.

Rules (these exist because a cache that stores a bad answer repeats it forever):
  - Key = sha256(file bytes) + perspective + PIPELINE_VERSION. Bump PIPELINE_VERSION whenever
    prompts, scoring or pipeline logic change, so old results are never served.
  - Degraded results (no clauses) are never stored.
  - Separate SQLite file from history, so it can be deleted any time without losing history.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Bump when prompts / scoring / pipeline behaviour changes.
PIPELINE_VERSION = "2026-11-30.1"


def _db_path() -> Path:
    override = os.getenv("LEXGUARD_CACHE_DB")
    return Path(override) if override else Path(__file__).parent.parent / "lexguard_cache.db"


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_cache (
            cache_key     TEXT PRIMARY KEY,
            created_at    TEXT NOT NULL,
            response_json TEXT NOT NULL,
            document_text TEXT NOT NULL
        )
        """
    )
    return conn


def make_key(file_bytes: bytes, perspective: str = "") -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()
    return f"{digest}:{perspective}:{PIPELINE_VERSION}"


def is_cacheable(response: dict[str, Any]) -> bool:
    """Only complete answers are cached: a report with no clauses is a failed analysis."""
    report = response.get("report") or {}
    return bool(report.get("clauses"))


def get_cached(key: str) -> tuple[dict[str, Any], str] | None:
    """Return (response_dict, document_text) or None. Never raises."""
    try:
        with _conn() as conn:
            row = conn.execute(
                "SELECT response_json, document_text FROM analysis_cache WHERE cache_key = ?", (key,)
            ).fetchone()
        if row:
            return json.loads(row[0]), row[1]
    except Exception as exc:  # cache problems must never break an analysis
        logger.warning("Cache read failed", extra={"error": str(exc)})
    return None


def put_cached(key: str, response: dict[str, Any], document_text: str) -> bool:
    """Store a finished analysis. Returns False (and stores nothing) for degraded results."""
    if not is_cacheable(response):
        logger.info("Not caching degraded analysis (no clauses)")
        return False
    try:
        with _conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO analysis_cache (cache_key, created_at, response_json, document_text) "
                "VALUES (?, ?, ?, ?)",
                (key, datetime.now(timezone.utc).isoformat(), json.dumps(response), document_text),
            )
        return True
    except Exception as exc:
        logger.warning("Cache write failed", extra={"error": str(exc)})
        return False
