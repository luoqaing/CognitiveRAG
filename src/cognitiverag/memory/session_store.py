"""SQLite session persistence & QA observability telemetry for CognitiveRAG."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional

from cognitiverag.models import EpisodicMemoryRecord


class SessionMetricsStore:
    """Persists learning episodes and QA latency/faithfulness telemetry in SQLite."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn_str = str(self.db_path)
            self._shared_conn: Optional[sqlite3.Connection] = None
        else:
            self._conn_str = ":memory:"
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        conn = sqlite3.connect(self._conn_str)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                episode_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                sequence_num INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer_summary TEXT NOT NULL,
                cited_doc_ids TEXT NOT NULL,
                concepts TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS qa_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                use_hybrid INTEGER NOT NULL,
                retrieved_count INTEGER NOT NULL,
                faithfulness REAL NOT NULL,
                latency_ms REAL NOT NULL,
                workflow_trace TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
        if self._shared_conn is None:
            conn.close()

    def save_episode(self, ep: EpisodicMemoryRecord) -> None:
        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO episodes
            (episode_id, session_id, sequence_num, question, answer_summary, cited_doc_ids, concepts, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ep.episode_id,
                ep.session_id,
                ep.sequence_num,
                ep.question,
                ep.answer_summary,
                json.dumps(ep.cited_doc_ids, ensure_ascii=False),
                json.dumps(ep.concepts, ensure_ascii=False),
                ep.timestamp,
            ),
        )
        conn.commit()
        if self._shared_conn is None:
            conn.close()

    def record_qa_metric(
        self,
        session_id: str,
        question: str,
        use_hybrid: bool,
        retrieved_count: int,
        faithfulness: float,
        latency_ms: float,
        workflow_trace: List[str],
    ) -> None:
        conn = self._connect()
        conn.execute(
            """
            INSERT INTO qa_metrics
            (session_id, question, use_hybrid, retrieved_count, faithfulness, latency_ms, workflow_trace, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                question,
                1 if use_hybrid else 0,
                retrieved_count,
                round(faithfulness, 4),
                round(latency_ms, 2),
                json.dumps(workflow_trace, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
        if self._shared_conn is None:
            conn.close()

    def metrics_summary(self, limit: int = 20) -> Dict[str, Any]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM qa_metrics ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        agg = conn.execute(
            """
            SELECT COUNT(*) AS total_queries,
                   AVG(faithfulness) AS avg_faithfulness,
                   AVG(latency_ms) AS avg_latency_ms,
                   AVG(retrieved_count) AS avg_retrieved
            FROM qa_metrics
            """
        ).fetchone()
        if self._shared_conn is None:
            conn.close()
        return {
            "aggregate": {
                "total_queries": int(agg["total_queries"] or 0),
                "avg_faithfulness": round(float(agg["avg_faithfulness"] or 0.0), 4),
                "avg_latency_ms": round(float(agg["avg_latency_ms"] or 0.0), 2),
                "avg_retrieved": round(float(agg["avg_retrieved"] or 0.0), 2),
            },
            "recent_queries": [dict(r) for r in rows],
        }
