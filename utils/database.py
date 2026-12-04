"""SQLite persistence for uploaded videos, analysis runs, events, and reports."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from config import DATABASE_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


class Database:
    """Small connection-per-operation SQLite repository."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else DATABASE_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sha256 TEXT NOT NULL UNIQUE,
                    original_name TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER NOT NULL REFERENCES videos(id),
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    sampling_interval_seconds REAL NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    request_key TEXT,
                    current_stage TEXT NOT NULL DEFAULT 'queued',
                    progress_percent INTEGER NOT NULL DEFAULT 0,
                    video_metadata_json TEXT,
                    event_count INTEGER NOT NULL DEFAULT 0,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
                    event_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    object_class TEXT NOT NULL DEFAULT '',
                    start_timestamp_seconds REAL NOT NULL,
                    end_timestamp_seconds REAL NOT NULL,
                    start_timestamp TEXT NOT NULL,
                    end_timestamp TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    confidence REAL,
                    description TEXT NOT NULL,
                    interpretation TEXT NOT NULL DEFAULT 'observed_visual_event',
                    evidence_json TEXT NOT NULL DEFAULT '{}',
                    event_json TEXT NOT NULL,
                    UNIQUE(run_id, event_id)
                );

                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
                    report_type TEXT NOT NULL,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(run_id, report_type)
                );

                CREATE INDEX IF NOT EXISTS idx_analysis_runs_status ON analysis_runs(status);
                CREATE INDEX IF NOT EXISTS idx_events_run_start ON events(run_id, start_timestamp_seconds);
                """
            )
            # Additive migration for existing project databases. Existing table
            # names, columns, query methods, and records are preserved.
            existing_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(analysis_runs)").fetchall()
            }
            for column_name, declaration in (
                ("request_key", "TEXT"),
                ("current_stage", "TEXT NOT NULL DEFAULT 'queued'"),
                ("progress_percent", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if column_name not in existing_columns:
                    connection.execute(f"ALTER TABLE analysis_runs ADD COLUMN {column_name} {declaration}")
            connection.execute(
                """CREATE UNIQUE INDEX IF NOT EXISTS idx_analysis_runs_request_key
                   ON analysis_runs(request_key)
                   WHERE request_key IS NOT NULL AND status IN ('processing', 'complete')"""
            )

    def register_video(self, sha256: str, original_name: str, stored_path: str | Path, size_bytes: int) -> int:
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO videos (sha256, original_name, stored_path, size_bytes, uploaded_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(sha256) DO UPDATE SET original_name=excluded.original_name,
                     stored_path=excluded.stored_path, size_bytes=excluded.size_bytes""",
                (sha256, original_name, str(Path(stored_path).resolve()), int(size_bytes), _utc_now()),
            )
            row = connection.execute("SELECT id FROM videos WHERE sha256 = ?", (sha256,)).fetchone()
            return int(row["id"])

    def create_analysis_run(
        self,
        video_id: int,
        sampling_interval_seconds: float,
        confidence_threshold: float,
        request_key: str | None = None,
    ) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                """INSERT INTO analysis_runs
                   (video_id, status, started_at, sampling_interval_seconds, confidence_threshold,
                    request_key, current_stage, progress_percent)
                   VALUES (?, 'processing', ?, ?, ?, ?, 'queued', 0)""",
                (video_id, _utc_now(), float(sampling_interval_seconds), float(confidence_threshold), request_key),
            )
            return int(cursor.lastrowid)

    def create_or_get_analysis_run(
        self,
        video_id: int,
        sampling_interval_seconds: float,
        confidence_threshold: float,
        request_key: str,
    ) -> tuple[int, bool]:
        """Return an active/completed run for the same request, or create one.

        Failed runs release their partial unique key and can be retried.
        """
        with self._connection() as connection:
            existing = connection.execute(
                """SELECT id FROM analysis_runs WHERE request_key=?
                   AND status IN ('processing', 'complete') ORDER BY id DESC LIMIT 1""",
                (request_key,),
            ).fetchone()
            if existing:
                return int(existing["id"]), False
            try:
                cursor = connection.execute(
                    """INSERT INTO analysis_runs
                       (video_id, status, started_at, sampling_interval_seconds, confidence_threshold,
                        request_key, current_stage, progress_percent)
                       VALUES (?, 'processing', ?, ?, ?, ?, 'queued', 0)""",
                    (video_id, _utc_now(), float(sampling_interval_seconds), float(confidence_threshold), request_key),
                )
                return int(cursor.lastrowid), True
            except sqlite3.IntegrityError:
                # Another worker may have inserted this idempotency key after
                # our SELECT. Resolve that race without creating a duplicate.
                existing = connection.execute(
                    "SELECT id FROM analysis_runs WHERE request_key=? AND status IN ('processing','complete') ORDER BY id DESC LIMIT 1",
                    (request_key,),
                ).fetchone()
                if existing:
                    return int(existing["id"]), False
                raise

    def get_video(self, video_id: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM videos WHERE id=?", (int(video_id),)).fetchone()
        return dict(row) if row else None

    def update_analysis_progress(self, run_id: int, current_stage: str, progress_percent: int) -> None:
        progress = max(0, min(99, int(progress_percent)))
        with self._connection() as connection:
            cursor = connection.execute(
                """UPDATE analysis_runs SET current_stage=?, progress_percent=?
                   WHERE id=? AND status='processing'""",
                (str(current_stage), progress, int(run_id)),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Analysis run {run_id} is missing or no longer processing.")

    @staticmethod
    def _store_events(connection: sqlite3.Connection, run_id: int, events: list[Mapping[str, Any]]) -> None:
        for index, event in enumerate(events, start=1):
            confidence = event.get("mean_detection_confidence", event.get("confidence", event.get("cue_confidence")))
            connection.execute(
                """INSERT INTO events
                   (run_id, event_id, event_type, object_class, start_timestamp_seconds,
                    end_timestamp_seconds, start_timestamp, end_timestamp, duration_seconds,
                    confidence, description, interpretation, evidence_json, event_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(run_id, event_id) DO UPDATE SET
                     event_type=excluded.event_type, object_class=excluded.object_class,
                     start_timestamp_seconds=excluded.start_timestamp_seconds,
                     end_timestamp_seconds=excluded.end_timestamp_seconds,
                     start_timestamp=excluded.start_timestamp, end_timestamp=excluded.end_timestamp,
                     duration_seconds=excluded.duration_seconds, confidence=excluded.confidence,
                     description=excluded.description, interpretation=excluded.interpretation,
                     evidence_json=excluded.evidence_json, event_json=excluded.event_json""",
                (
                    run_id,
                    str(event.get("event_id") or f"event_{index:04d}"),
                    str(event.get("event_type", "unknown")),
                    str(event.get("object_class", "")),
                    float(event.get("start_timestamp_seconds", 0.0) or 0.0),
                    float(event.get("end_timestamp_seconds", 0.0) or 0.0),
                    str(event.get("start_timestamp", "00:00:00.000")),
                    str(event.get("end_timestamp", "00:00:00.000")),
                    float(event.get("duration_seconds", 0.0) or 0.0),
                    float(confidence) if confidence is not None else None,
                    str(event.get("description", "")),
                    str(event.get("interpretation", "observed_visual_event")),
                    _json(event.get("evidence_references", {})),
                    _json(dict(event)),
                ),
            )

    def persist_analysis_events(self, run_id: int, video_metadata: Mapping[str, Any], events: list[Mapping[str, Any]]) -> None:
        """Persist metadata and event/evidence rows before report rendering."""
        with self._connection() as connection:
            self._store_events(connection, int(run_id), events)
            connection.execute(
                """UPDATE analysis_runs SET video_metadata_json=?, event_count=?
                   WHERE id=? AND status='processing'""",
                (_json(dict(video_metadata)), len(events), int(run_id)),
            )

    def save_report_paths(self, run_id: int, report_paths: Mapping[str, str | Path]) -> None:
        with self._connection() as connection:
            for report_type, path in report_paths.items():
                connection.execute(
                    """INSERT INTO reports (run_id, report_type, path, created_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(run_id, report_type) DO UPDATE SET path=excluded.path, created_at=excluded.created_at""",
                    (int(run_id), str(report_type).lower(), str(Path(path).resolve()), _utc_now()),
                )

    def complete_analysis(
        self,
        run_id: int,
        video_metadata: Mapping[str, Any],
        events: list[Mapping[str, Any]],
        report_paths: Mapping[str, str | Path],
    ) -> None:
        with self._connection() as connection:
            run = connection.execute("SELECT id FROM analysis_runs WHERE id = ?", (run_id,)).fetchone()
            if run is None:
                raise ValueError(f"Analysis run {run_id} does not exist.")

            self._store_events(connection, run_id, events)

            connection.execute(
                """UPDATE analysis_runs SET status='complete', finished_at=?, current_stage='complete',
                   progress_percent=100, video_metadata_json=?, event_count=?, error=NULL
                   WHERE id=?""",
                (_utc_now(), _json(dict(video_metadata)), len(events), run_id),
            )
            for report_type, path in report_paths.items():
                connection.execute(
                    """INSERT INTO reports (run_id, report_type, path, created_at)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(run_id, report_type) DO UPDATE SET path=excluded.path, created_at=excluded.created_at""",
                    (run_id, report_type.lower(), str(Path(path).resolve()), _utc_now()),
                )

    def fail_analysis(self, run_id: int, error: str, *, status: str = "failed") -> None:
        if status not in {"failed", "interrupted"}:
            raise ValueError("status must be 'failed' or 'interrupted'")
        with self._connection() as connection:
            connection.execute(
                "UPDATE analysis_runs SET status=?, current_stage=?, finished_at=?, error=? WHERE id=?",
                (status, status, _utc_now(), str(error), run_id),
            )

    def get_dashboard_metrics(self) -> dict[str, int]:
        with self._connection() as connection:
            videos = connection.execute(
                "SELECT COUNT(DISTINCT video_id) AS total FROM analysis_runs WHERE status='complete'"
            ).fetchone()["total"]
            events = connection.execute(
                """SELECT e.event_type, COUNT(*) AS total FROM events e
                   JOIN analysis_runs r ON r.id=e.run_id WHERE r.status='complete' GROUP BY e.event_type"""
            ).fetchall()
        counts = {row["event_type"]: int(row["total"]) for row in events}
        return {
            "videos_analyzed": int(videos),
            "total_events": sum(counts.values()),
            "vehicle_detections": counts.get("vehicle_detection", 0),
            "pedestrian_detections": counts.get("pedestrian_detection", 0),
            "lane_departure_candidates": counts.get("lane_departure_candidate", 0),
            "event_counts_by_type": counts,
        }

    def get_recent_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT r.*, v.original_name, v.stored_path, v.size_bytes
                   FROM analysis_runs r JOIN videos v ON v.id=r.video_id
                   ORDER BY r.id DESC LIMIT ?""",
                (max(1, int(limit)),),
            ).fetchall()
        return [self._run_row(row) for row in rows]

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT r.*, v.original_name, v.stored_path, v.size_bytes
                   FROM analysis_runs r JOIN videos v ON v.id=r.video_id WHERE r.id=?""",
                (run_id,),
            ).fetchone()
        return self._run_row(row) if row else None

    @staticmethod
    def _run_row(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        raw = result.pop("video_metadata_json", None)
        result["video_metadata"] = json.loads(raw) if raw else {}
        return result

    def get_events(self, run_id: int | None = None) -> list[dict[str, Any]]:
        query = """SELECT e.*, r.started_at, v.original_name FROM events e
                   JOIN analysis_runs r ON r.id=e.run_id JOIN videos v ON v.id=r.video_id
                   WHERE r.status='complete'"""
        params: tuple[Any, ...] = ()
        if run_id is not None:
            query += " AND e.run_id=?"
            params = (int(run_id),)
        query += " ORDER BY r.started_at DESC, e.start_timestamp_seconds, e.id"
        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
        events = []
        for row in rows:
            event = dict(row)
            event["evidence_references"] = json.loads(event.pop("evidence_json") or "{}")
            event["event"] = json.loads(event.pop("event_json") or "{}")
            events.append(event)
        return events

    def get_reports(self, run_id: int) -> dict[str, str]:
        with self._connection() as connection:
            rows = connection.execute("SELECT report_type, path FROM reports WHERE run_id=?", (int(run_id),)).fetchall()
        return {str(row["report_type"]): str(row["path"]) for row in rows}


__all__ = ["Database"]
