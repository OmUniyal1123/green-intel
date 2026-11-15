"""
Durable record of every prediction served, and the feedback users give on it.

WHY
---
Until now a prediction existed only long enough to render a page. That makes
three things impossible: knowing what users actually enter, measuring how often
the out-of-distribution guard fires in the real world, and collecting the
ground-truth labels needed to evaluate the model on anything other than the
public benchmark it was trained on.

SQLite is the right choice for alpha: one file, no server, no ops. It will stop
being the right choice at roughly the point where concurrent writes matter -- a
few writes per second -- at which point the swap is to Postgres behind the same
functions in this module, not a rewrite of the routes.

PRIVACY
-------
Rows hold soil readings and a request id. No names, emails or precise locations.
If location is ever added, it becomes personal data and needs a retention policy
and a privacy notice before it is collected, not after.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contract import FEATURES

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id             TEXT PRIMARY KEY,
    created_at     TEXT NOT NULL,
    request_id     TEXT,
    source         TEXT NOT NULL,          -- 'web' | 'api' | 'batch'
    n              REAL, p REAL, k REAL,
    temperature    REAL, humidity REAL, ph REAL, rainfall REAL,
    prediction     TEXT NOT NULL,
    confidence     REAL,
    reliability    TEXT,
    out_of_support TEXT,                   -- comma-separated feature names
    model_name     TEXT,
    feedback       TEXT,                   -- 'correct' | 'incorrect' | NULL
    feedback_crop  TEXT,                   -- what the user says it should be
    feedback_note  TEXT,
    feedback_at    TEXT
);

CREATE INDEX IF NOT EXISTS ix_pred_created  ON predictions (created_at DESC);
CREATE INDEX IF NOT EXISTS ix_pred_reliab   ON predictions (reliability);
CREATE INDEX IF NOT EXISTS ix_pred_feedback ON predictions (feedback);

CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_COLUMNS = ("n", "p", "k", "temperature", "humidity", "ph", "rainfall")


class Storage:
    """A thin wrapper over one SQLite file. Safe to share across threads."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self.enabled = False

    def init(self, path: Path) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._path = path
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                    ("schema_version", str(SCHEMA_VERSION)),
                )
            self.enabled = True
            log.info("prediction store ready at %s", path)
            return True
        except Exception as exc:  # noqa: BLE001
            # Logging a prediction is valuable, but not worth failing the
            # request the user actually asked for.
            self.enabled = False
            log.error("prediction store unavailable (%s): predictions will not be recorded", exc)
            return False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._path is None:
            raise RuntimeError("Storage.init() has not been called")
        # A fresh connection per operation: sqlite3 connections are not safe to
        # share between threads, and these operations are far too short for
        # pooling to be worth the complexity.
        conn = sqlite3.connect(self._path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            # WAL lets readers (the /admin page) run while a write is in flight.
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -------------------------------------------------------------- writes

    def record(
        self,
        values: Mapping[str, float],
        prediction: str,
        confidence: float | None,
        reliability: str,
        out_of_support: Sequence[str],
        model_name: str | None,
        request_id: str | None,
        source: str = "web",
    ) -> str | None:
        """Persist one prediction. Returns its id, or None if storage is off."""
        if not self.enabled:
            return None
        row_id = uuid.uuid4().hex
        try:
            with self._connect() as conn:
                conn.execute(
                    f"""INSERT INTO predictions
                        (id, created_at, request_id, source, {", ".join(_COLUMNS)},
                         prediction, confidence, reliability, out_of_support, model_name)
                        VALUES (?, ?, ?, ?, {", ".join("?" * len(_COLUMNS))}, ?, ?, ?, ?, ?)""",
                    (
                        row_id,
                        datetime.now(UTC).isoformat(timespec="seconds"),
                        request_id,
                        source,
                        *[values.get(f) for f in FEATURES],
                        prediction,
                        confidence,
                        reliability,
                        ",".join(out_of_support) or None,
                        model_name,
                    ),
                )
            return row_id
        except Exception:  # noqa: BLE001
            log.exception("failed to record prediction")
            return None

    def record_feedback(
        self,
        prediction_id: str,
        verdict: str,
        actual_crop: str | None = None,
        note: str | None = None,
    ) -> bool:
        """Attach a user verdict to a stored prediction. Returns False if unknown."""
        if not self.enabled:
            return False
        if verdict not in {"correct", "incorrect"}:
            raise ValueError("verdict must be 'correct' or 'incorrect'")
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """UPDATE predictions
                       SET feedback = ?, feedback_crop = ?, feedback_note = ?, feedback_at = ?
                       WHERE id = ?""",
                    (
                        verdict,
                        (actual_crop or None),
                        (note or None),
                        datetime.now(UTC).isoformat(timespec="seconds"),
                        prediction_id,
                    ),
                )
                return cur.rowcount > 0
        except Exception:  # noqa: BLE001
            log.exception("failed to record feedback")
            return False

    # --------------------------------------------------------------- reads

    def recent(self, limit: int = 100, only_flagged: bool = False) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        clause = "WHERE reliability != 'ok'" if only_flagged else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM predictions {clause} ORDER BY created_at DESC LIMIT ?",
                (min(limit, 1000),),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        """The numbers worth watching during an alpha."""
        if not self.enabled:
            return {"enabled": False}
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            by_reliability = {
                r["reliability"]: r["n"]
                for r in conn.execute(
                    "SELECT reliability, COUNT(*) AS n FROM predictions GROUP BY reliability"
                )
            }
            fb = {
                r["feedback"]: r["n"]
                for r in conn.execute(
                    "SELECT feedback, COUNT(*) AS n FROM predictions "
                    "WHERE feedback IS NOT NULL GROUP BY feedback"
                )
            }
            top = [
                dict(r)
                for r in conn.execute(
                    "SELECT prediction AS crop, COUNT(*) AS n FROM predictions "
                    "GROUP BY prediction ORDER BY n DESC LIMIT 8"
                )
            ]
            avg_conf = conn.execute(
                "SELECT AVG(confidence) FROM predictions WHERE confidence IS NOT NULL"
            ).fetchone()[0]
            # The headline alpha metric: of the predictions users judged, how
            # many were right? This is the only accuracy number measured on
            # real use rather than on the benchmark the model was trained on.
            correct, incorrect = fb.get("correct", 0), fb.get("incorrect", 0)
            judged = correct + incorrect

        return {
            "enabled": True,
            "total": total,
            "by_reliability": by_reliability,
            "flagged_pct": round(
                (total - by_reliability.get("ok", 0)) / total * 100, 1
            ) if total else 0.0,
            "avg_confidence": round(avg_conf, 2) if avg_conf is not None else None,
            "top_crops": top,
            "feedback": {
                "correct": correct,
                "incorrect": incorrect,
                "judged": judged,
                "coverage_pct": round(judged / total * 100, 1) if total else 0.0,
                "observed_accuracy_pct": round(correct / judged * 100, 1) if judged else None,
            },
        }


storage = Storage()
