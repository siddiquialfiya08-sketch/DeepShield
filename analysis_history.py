import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepshield_history.db")


def _connect(db_path: Optional[str] = None):
    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db(db_path: Optional[str] = None) -> str:
    """Create the SQLite database and the analyses table if missing."""
    path = db_path or DEFAULT_DB_PATH
    conn = _connect(path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                media_type TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                prob_real REAL NOT NULL,
                source TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        conn.commit()
    finally:
        conn.close()
    return path


def save_analysis_record(
    media_type: str,
    label: str,
    confidence: float,
    prob_real: float,
    source: str,
    details: Optional[Dict[str, Any]] = None,
    db_path: Optional[str] = None,
) -> int:
    """Persist a completed analysis result in the local history database."""
    path = initialize_db(db_path)
    payload = json.dumps(details or {}, ensure_ascii=False)
    created_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    conn = _connect(path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO analyses (created_at, media_type, label, confidence, prob_real, source, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (created_at, media_type, label, confidence, prob_real, source, payload),
        )
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def get_recent_results(limit: int = 8, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return recent records for display in the dashboard and history panel."""
    path = initialize_db(db_path)
    conn = _connect(path)
    try:
        rows = conn.execute(
            """
            SELECT id, created_at, media_type, label, confidence, prob_real, source, details
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        items = []
        for row in rows:
            details = {}
            try:
                details = json.loads(row["details"] or "{}")
            except Exception:
                details = {}
            items.append(
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "media_type": row["media_type"],
                    "label": row["label"],
                    "confidence": float(row["confidence"]),
                    "prob_real": float(row["prob_real"]),
                    "source": row["source"],
                    "details": details,
                }
            )
        return items
    finally:
        conn.close()


def get_summary(db_path: Optional[str] = None) -> Dict[str, int]:
    """Return aggregate counts for the dashboard cards."""
    path = initialize_db(db_path)
    conn = _connect(path)
    try:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN label = 'Real' THEN 1 ELSE 0 END) AS real,
                SUM(CASE WHEN label = 'Fake' THEN 1 ELSE 0 END) AS fake,
                SUM(CASE WHEN label = 'Needs Human Review' THEN 1 ELSE 0 END) AS review,
                AVG(prob_real) AS avg_prob_real
            FROM analyses
            """
        ).fetchone()
        summary = {
            "total": int(row["total"] or 0),
            "real": int(row["real"] or 0),
            "fake": int(row["fake"] or 0),
            "review": int(row["review"] or 0),
            "avg_prob_real": float(row["avg_prob_real"] or 0.0),
        }
        return summary
    finally:
        conn.close()
