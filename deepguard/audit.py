"""Tamper-evident, hash-chained audit log.

Each record stores ``curr_hash = SHA-256(canonical(id, ts_utc, user, event,
details_json, prev_hash))``. The first record is a GENESIS record whose
``prev_hash`` is ``"0" * 64``. Records never contain images or filenames, only
IDs and hashes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from deepguard.db import get_connection, init_db

GENESIS_PREV_HASH = "0" * 64
GENESIS_EVENT = "GENESIS"

# Keys that must never be written to the audit log.
_FORBIDDEN_KEYS = {"filename", "file_name", "name", "image", "image_bytes", "raw", "bytes", "password"}


def compute_record_hash(
    rec_id: int, ts_utc: str, user: str, event: str, details_json: str, prev_hash: str
) -> str:
    """Return SHA-256 hex over a canonical JSON encoding of the record fields."""
    payload = json.dumps(
        [int(rec_id), ts_utc, user, event, details_json, prev_hash],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sanitize(details: dict | None) -> str:
    clean = {k: v for k, v in (details or {}).items() if k.lower() not in _FORBIDDEN_KEYS}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str)


def _insert(conn, user: str, event: str, details_json: str) -> dict:
    last = conn.execute(
        "SELECT id, curr_hash FROM audit_log ORDER BY id DESC LIMIT 1;"
    ).fetchone()
    if last is None:
        rec_id, prev_hash = 1, GENESIS_PREV_HASH
    else:
        rec_id, prev_hash = int(last["id"]) + 1, last["curr_hash"]
    ts_utc = datetime.now(timezone.utc).isoformat()
    curr_hash = compute_record_hash(rec_id, ts_utc, user, event, details_json, prev_hash)
    conn.execute(
        """
        INSERT INTO audit_log (id, ts_utc, user, event, details_json, prev_hash, curr_hash)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (rec_id, ts_utc, user, event, details_json, prev_hash, curr_hash),
    )
    return {
        "id": rec_id,
        "ts_utc": ts_utc,
        "user": user,
        "event": event,
        "details_json": details_json,
        "prev_hash": prev_hash,
        "curr_hash": curr_hash,
    }


def ensure_genesis(db_path: Path | str | None = None) -> None:
    """Create the GENESIS record if the log is empty."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        if conn.execute("SELECT 1 FROM audit_log LIMIT 1;").fetchone() is None:
            _insert(conn, "system", GENESIS_EVENT, _sanitize({"note": "audit chain start"}))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def append_event(
    user: str,
    event: str,
    details: dict | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Append an event to the chain (creating GENESIS first if needed)."""
    ensure_genesis(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE;")
        rec = _insert(conn, str(user), str(event), _sanitize(details))
        conn.commit()
        return rec
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def username_for(user_id: int, db_path: Path | str | None = None) -> str:
    """Resolve a user id to its username (falls back to 'uid:<id>')."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT username FROM users WHERE id = ?;", (user_id,)).fetchone()
    return row["username"] if row else f"uid:{user_id}"


def list_records(db_path: Path | str | None = None) -> list[dict]:
    """Return every audit record in id order."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, ts_utc, user, event, details_json, prev_hash, curr_hash "
            "FROM audit_log ORDER BY id ASC;"
        ).fetchall()
    return [dict(r) for r in rows]


def verify_records(records: list[dict]) -> dict:
    """Verify a list of records. Returns {ok, checked, broken_id, reason, expected, found}."""
    prev = GENESIS_PREV_HASH
    for i, r in enumerate(records):
        if i == 0 and r["event"] != GENESIS_EVENT:
            return _broken(r, i, "first record is not GENESIS", GENESIS_EVENT, r["event"])
        if r["prev_hash"] != prev:
            return _broken(r, i, "prev_hash does not match previous record's curr_hash", prev, r["prev_hash"])
        recomputed = compute_record_hash(
            r["id"], r["ts_utc"], r["user"], r["event"], r["details_json"], r["prev_hash"]
        )
        if recomputed != r["curr_hash"]:
            return _broken(r, i, "curr_hash does not match recomputed SHA-256 of record", recomputed, r["curr_hash"])
        prev = r["curr_hash"]
    return {"ok": True, "checked": len(records), "broken_id": None, "reason": None,
            "expected": None, "found": None}


def _broken(r: dict, checked: int, reason: str, expected: str, found: str) -> dict:
    return {"ok": False, "checked": checked, "broken_id": int(r["id"]), "reason": reason,
            "expected": expected, "found": found}


def verify_chain(db_path: Path | str | None = None) -> dict:
    """Verify the stored audit chain. ``broken_id`` is the first bad record id or None."""
    return verify_records(list_records(db_path))
