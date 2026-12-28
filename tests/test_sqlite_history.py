import sqlite3

from wyoming_cohere_transcribe.sqlite_history import SQLiteHistory


def test_sqlite_history_persists_records_and_stats(tmp_path):
    db_path = tmp_path / "history.db"
    history = SQLiteHistory(db_path)
    history.add(
        record_id="one",
        transcript="hello",
        audio_seconds=2,
        inference_seconds=1,
    )

    reloaded = SQLiteHistory(db_path)
    snapshot = reloaded.snapshot()

    assert snapshot["detections"][0]["transcript"] == "hello"
    assert snapshot["stats"]["median_rtf"] == 0.5
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM stats").fetchone()[0] == 1
        assert connection.execute("SELECT median_rtf FROM stats").fetchone()[0] == 0.5


def test_sqlite_history_recreates_deleted_database(tmp_path):
    db_path = tmp_path / "history.db"
    history = SQLiteHistory(db_path)
    history.add(record_id="old", transcript="old", audio_seconds=1, inference_seconds=1)
    db_path.unlink()

    history.add(record_id="new", transcript="new", audio_seconds=1, inference_seconds=1)

    snapshot = history.snapshot()
    assert [record["id"] for record in snapshot["detections"]] == ["new"]
    assert db_path.exists()


def test_sqlite_history_recovers_corrupted_database(tmp_path):
    db_path = tmp_path / "history.db"
    db_path.write_bytes(b"not a sqlite database")

    history = SQLiteHistory(db_path)
    history.add(record_id="new", transcript="recovered", audio_seconds=1, inference_seconds=1)

    assert history.snapshot()["detections"][0]["transcript"] == "recovered"
    assert list(tmp_path.glob("history.db.corrupted-*"))


def test_sqlite_history_enforces_limit_and_eviction_callback(tmp_path):
    evicted = []
    history = SQLiteHistory(tmp_path / "history.db", limit=1, on_evict=evicted.append)
    history.add(record_id="old", transcript="old", audio_seconds=1, inference_seconds=1)
    history.add(record_id="new", transcript="new", audio_seconds=1, inference_seconds=1)

    assert [record["id"] for record in history.snapshot()["detections"]] == ["new"]
    assert [record.id for record in evicted] == ["old"]


def test_sqlite_history_recovers_corruption_during_runtime(tmp_path):
    db_path = tmp_path / "history.db"
    history = SQLiteHistory(db_path)
    history.add(record_id="old", transcript="old", audio_seconds=1, inference_seconds=1)
    db_path.write_bytes(b"corrupted while running")

    history.add(record_id="new", transcript="new", audio_seconds=1, inference_seconds=1)

    assert history.snapshot()["detections"][0]["transcript"] == "new"
    assert list(tmp_path.glob("history.db.corrupted-*"))
