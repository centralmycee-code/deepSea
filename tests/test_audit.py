"""Fast tests for the hash-chained audit log."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

from cryptography.fernet import Fernet
from PIL import Image

from deepguard.audit import GENESIS_PREV_HASH, list_records, verify_chain
from deepguard.auth import authenticate_user, register_user
from deepguard.vault import add_vault_image, delete_vault_image


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 200, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_chain_records_events_without_filenames(tmp_path: Path) -> None:
    db = tmp_path / "a.db"
    register_user("alice", "secret123", db_path=db)
    u = authenticate_user("alice", "secret123", db_path=db)
    rec = add_vault_image(u["id"], "secret_name.png", _png(), db_path=db, fernet_key=Fernet.generate_key())
    assert delete_vault_image(u["id"], rec["image_id"], db_path=db)

    recs = list_records(db)
    assert [r["event"] for r in recs] == ["GENESIS", "register", "login", "upload", "delete"]
    assert recs[0]["prev_hash"] == GENESIS_PREV_HASH
    assert all("secret_name" not in r["details_json"] for r in recs)
    assert verify_chain(db)["ok"]


def test_verify_detects_first_broken_record(tmp_path: Path) -> None:
    db = tmp_path / "b.db"
    register_user("bob", "secret123", db_path=db)
    authenticate_user("bob", "secret123", db_path=db)
    authenticate_user("bob", "wrongpw", db_path=db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE audit_log SET user = 'mallory' WHERE id = 3;")
    res = verify_chain(db)
    assert not res["ok"] and res["broken_id"] == 3
