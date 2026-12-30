import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


DB_PATH = Path(__file__).with_name("lens.db")
GENESIS_HASH = "GENESIS_0000"


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                platform TEXT NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                extracted_json TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                record_hash TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                pair_key TEXT PRIMARY KEY,
                user_a TEXT NOT NULL,
                user_b TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
                decided_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS records_username_idx ON records(username)"
        )


def save_record(
    username: str,
    platform: str,
    role: str,
    message: str,
    extracted: dict[str, Any],
    timestamp: str | None = None,
) -> dict[str, Any]:
    username = username.strip()
    platform = platform.strip()
    if not username or not platform:
        raise ValueError("Username and platform are required.")

    if timestamp:
        timestamp = timestamp.strip()
    else:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    extracted_json = json.dumps(extracted, sort_keys=True, ensure_ascii=False)
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        previous = connection.execute(
            "SELECT record_hash FROM records ORDER BY id DESC LIMIT 1"
        ).fetchone()
        prev_hash = previous["record_hash"] if previous else GENESIS_HASH
        hash_input = "|".join(
            (prev_hash, username, platform, role, message, timestamp)
        )
        record_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()

        seen = connection.execute(
            """
            SELECT MIN(first_seen) AS first_seen, MAX(last_seen) AS last_seen
            FROM records WHERE username = ?
            """,
            (username,),
        ).fetchone()
        first_seen = min(timestamp, seen["first_seen"] or timestamp)
        last_seen = max(timestamp, seen["last_seen"] or timestamp)
        cursor = connection.execute(
            """
            INSERT INTO records (
                username, platform, role, message, extracted_json, timestamp,
                first_seen, last_seen, prev_hash, record_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                platform,
                role,
                message,
                extracted_json,
                timestamp,
                first_seen,
                last_seen,
                prev_hash,
                record_hash,
            ),
        )
        connection.execute(
            """
            UPDATE records SET first_seen = ?, last_seen = ? WHERE username = ?
            """,
            (first_seen, last_seen, username),
        )
        return {
            "id": cursor.lastrowid,
            "username": username,
            "platform": platform,
            "role": role,
            "message": message,
            "extracted": extracted,
            "extracted_json": extracted_json,
            "timestamp": timestamp,
            "first_seen": first_seen,
            "last_seen": last_seen,
            "prev_hash": prev_hash,
            "record_hash": record_hash,
        }


def load_all_records() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute("SELECT * FROM records ORDER BY id").fetchall()
    records: list[dict[str, Any]] = []
    for row in rows:
        record = dict(row)
        record["extracted"] = json.loads(record["extracted_json"])
        records.append(record)
    return records


def save_decision(
    pair_key: str, user_a: str, user_b: str, status: str
) -> None:
    status = status.upper()
    if status not in {"PENDING", "APPROVED", "REJECTED"}:
        raise ValueError("Decision status must be PENDING, APPROVED, or REJECTED.")
    decided_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO decisions (pair_key, user_a, user_b, status, decided_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(pair_key) DO UPDATE SET
                user_a = excluded.user_a,
                user_b = excluded.user_b,
                status = excluded.status,
                decided_at = excluded.decided_at
            """,
            (pair_key, user_a, user_b, status, decided_at),
        )


def load_decisions() -> dict[str, dict[str, str]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT pair_key, user_a, user_b, status, decided_at FROM decisions"
        ).fetchall()
    return {row["pair_key"]: dict(row) for row in rows}
