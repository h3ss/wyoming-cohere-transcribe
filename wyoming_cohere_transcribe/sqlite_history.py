"""SQLite-backed bounded detection history and persistent statistics."""

from __future__ import annotations

import logging
import sqlite3
import time
import uuid
from pathlib import Path
from threading import RLock
from typing import Callable, Optional

from .history import DetectionHistory, DetectionRecord

_LOGGER = logging.getLogger(__name__)

_COLUMNS = (
    "id, timestamp, transcript, audio_seconds, inference_seconds, "
    "audio_filename, language, model_id"
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    transcript TEXT NOT NULL,
    audio_seconds REAL NOT NULL,
    inference_seconds REAL NOT NULL,
    audio_filename TEXT,
    language TEXT NOT NULL,
    model_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS stats (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    count INTEGER NOT NULL,
    window_limit INTEGER NOT NULL,
    mean_rtf REAL,
    median_rtf REAL,
    mean_throughput REAL,
    fastest_rtf REAL,
    slowest_rtf REAL,
    total_audio_seconds REAL NOT NULL,
    total_inference_seconds REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class SQLiteHistory:
    """Persist the most recent detections and their aggregate statistics."""

    def __init__(
        self,
        db_path: str | Path,
        limit: int = 20,
        on_evict: Optional[Callable[[DetectionRecord], None]] = None,
    ) -> None:
        if limit <= 0:
            raise ValueError("history limit must be greater than zero")
        self.db_path = Path(db_path).expanduser()
        self._limit = limit
        self._on_evict = on_evict
        self._lock = RLock()
        self._fallback: Optional[DetectionHistory] = None
        evicted = []
        try:
            with self._lock:
                connection = self._open()
                try:
                    evicted = self._trim_and_write_stats(connection)
                    connection.commit()
                finally:
                    connection.close()
        except (sqlite3.Error, OSError) as exc:
            _LOGGER.warning(
                "SQLite history unavailable; using in-memory fallback: %s", exc
            )
            self._fallback = DetectionHistory(limit, on_evict=on_evict)
        self._notify(evicted)

    @property
    def limit(self) -> int:
        return self._limit

    def add(
        self,
        *,
        transcript: str,
        audio_seconds: float,
        inference_seconds: float,
        audio_filename: Optional[str] = None,
        language: str = "auto",
        model_id: str = "",
        record_id: Optional[str] = None,
    ) -> DetectionRecord:
        values = {
            "record_id": record_id,
            "transcript": transcript,
            "audio_seconds": audio_seconds,
            "inference_seconds": inference_seconds,
            "audio_filename": audio_filename,
            "language": language,
            "model_id": model_id,
        }
        if self._fallback is not None:
            return self._fallback.add(**values)
        record = DetectionRecord(
            id=record_id or uuid.uuid4().hex,
            timestamp=time.time(),
            transcript=transcript,
            audio_seconds=audio_seconds,
            inference_seconds=inference_seconds,
            audio_filename=audio_filename,
            language=language,
            model_id=model_id,
        )
        evicted = []
        try:
            with self._lock:
                connection = self._open()
                try:
                    connection.execute(
                        f"INSERT INTO detections ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?)",
                        (
                            record.id,
                            record.timestamp,
                            record.transcript,
                            record.audio_seconds,
                            record.inference_seconds,
                            record.audio_filename,
                            record.language,
                            record.model_id,
                        ),
                    )
                    evicted = self._trim_and_write_stats(connection)
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
                finally:
                    connection.close()
        except (sqlite3.Error, OSError) as exc:
            _LOGGER.warning(
                "SQLite history write failed; using in-memory fallback: %s", exc
            )
            self._fallback = DetectionHistory(self._limit, on_evict=self._on_evict)
            return self._fallback.add(**values)
        self._notify(evicted)
        return record

    def snapshot(self) -> dict:
        if self._fallback is not None:
            return self._fallback.snapshot()
        try:
            with self._lock:
                connection = self._open()
                try:
                    records = self._recent_records(connection)
                    stats = self._read_stats(connection)
                    if stats is None:
                        stats = DetectionHistory._stats(records)
                        self._write_stats(connection, records)
                        connection.commit()
                    return {
                        "limit": self._limit,
                        "stats": stats,
                        "detections": [record.as_dict() for record in records],
                    }
                finally:
                    connection.close()
        except (sqlite3.Error, OSError) as exc:
            _LOGGER.warning(
                "SQLite history read failed; using in-memory fallback: %s", exc
            )
            self._fallback = DetectionHistory(self._limit, on_evict=self._on_evict)
            return self._fallback.snapshot()

    def _open(self):
        try:
            return self._open_raw()
        except (sqlite3.Error, OSError) as exc:
            _LOGGER.warning("Recovering SQLite history %s: %s", self.db_path, exc)
            self._recover()
            return self._open_raw()

    def _open_raw(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=5)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.executescript(_SCHEMA)
            # Force SQLite to read the schema before returning the connection.
            connection.execute("SELECT 1 FROM detections LIMIT 1").fetchone()
            connection.execute("SELECT 1 FROM stats LIMIT 1").fetchone()
            connection.commit()
        except Exception:
            connection.close()
            raise
        return connection

    def _recover(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            backup = self.db_path.with_name(
                f"{self.db_path.name}.corrupted-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
            )
            self.db_path.replace(backup)
            _LOGGER.warning("Backed up corrupted SQLite database to %s", backup)
        for suffix in ("-wal", "-shm"):
            try:
                Path(f"{self.db_path}{suffix}").unlink()
            except FileNotFoundError:
                pass

    def _trim_and_write_stats(self, connection) -> list[DetectionRecord]:
        rows = connection.execute(
            f"SELECT rowid, {_COLUMNS} FROM detections ORDER BY rowid ASC"
        ).fetchall()
        evicted_rows = rows[:-self._limit] if len(rows) > self._limit else []
        if evicted_rows:
            connection.executemany(
                "DELETE FROM detections WHERE rowid = ?",
                [(row[0],) for row in evicted_rows],
            )
            rows = rows[-self._limit :]
        records = [self._row_to_record(row[1:]) for row in rows]
        self._write_stats(connection, records)
        return [self._row_to_record(row[1:]) for row in evicted_rows]

    def _recent_records(self, connection) -> list[DetectionRecord]:
        rows = connection.execute(
            f"SELECT rowid, {_COLUMNS} FROM detections ORDER BY rowid DESC LIMIT ?",
            (self._limit,),
        ).fetchall()
        return [self._row_to_record(row[1:]) for row in rows]

    @staticmethod
    def _row_to_record(row) -> DetectionRecord:
        return DetectionRecord(
            id=row[0],
            timestamp=row[1],
            transcript=row[2],
            audio_seconds=row[3],
            inference_seconds=row[4],
            audio_filename=row[5],
            language=row[6],
            model_id=row[7],
        )

    def _write_stats(self, connection, records: list[DetectionRecord]) -> None:
        stats = DetectionHistory._stats(records)
        connection.execute(
            """
            INSERT INTO stats (
                id, count, window_limit, mean_rtf, median_rtf, mean_throughput,
                fastest_rtf, slowest_rtf, total_audio_seconds,
                total_inference_seconds, updated_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                count=excluded.count,
                window_limit=excluded.window_limit,
                mean_rtf=excluded.mean_rtf,
                median_rtf=excluded.median_rtf,
                mean_throughput=excluded.mean_throughput,
                fastest_rtf=excluded.fastest_rtf,
                slowest_rtf=excluded.slowest_rtf,
                total_audio_seconds=excluded.total_audio_seconds,
                total_inference_seconds=excluded.total_inference_seconds,
                updated_at=excluded.updated_at
            """,
            (
                stats["count"],
                self._limit,
                stats["mean_rtf"],
                stats["median_rtf"],
                stats["mean_throughput"],
                stats["fastest_rtf"],
                stats["slowest_rtf"],
                stats["total_audio_seconds"],
                stats["total_inference_seconds"],
                time.time(),
            ),
        )

    @staticmethod
    def _read_stats(connection) -> Optional[dict]:
        row = connection.execute(
            """
            SELECT count, mean_rtf, median_rtf, mean_throughput, fastest_rtf,
                   slowest_rtf, total_audio_seconds, total_inference_seconds
            FROM stats WHERE id = 1
            """
        ).fetchone()
        if row is None:
            return None
        return {
            "count": row[0],
            "mean_rtf": row[1],
            "median_rtf": row[2],
            "mean_throughput": row[3],
            "fastest_rtf": row[4],
            "slowest_rtf": row[5],
            "total_audio_seconds": row[6],
            "total_inference_seconds": row[7],
        }

    def _notify(self, records: list[DetectionRecord]) -> None:
        if self._on_evict is None:
            return
        for record in records:
            try:
                self._on_evict(record)
            except Exception as exc:
                _LOGGER.warning("Could not remove evicted detection audio: %s", exc)
