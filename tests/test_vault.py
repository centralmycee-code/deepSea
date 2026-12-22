"""Unit tests for authentication and encrypted digital image vault."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from PIL import Image
from streamlit.testing.v1 import AppTest

from deepguard.auth import authenticate_user, register_user
from deepguard.vault import (
    MAX_FILE_SIZE_BYTES,
    VaultValidationError,
    add_vault_image,
    delete_vault_image,
    get_vault_image_bytes,
    list_vault_images,
)


def _make_png_bytes(color: tuple[int, int, int] = (120, 40, 200), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_auth_register_and_login(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    ok, _ = register_user("alice", "secret123", db_path=db_path)
    assert ok
    ok_dup, _ = register_user("alice", "secret123", db_path=db_path)
    assert not ok_dup

    assert authenticate_user("alice", "wrongpw", db_path=db_path) is None
    user = authenticate_user("alice", "secret123", db_path=db_path)
    assert user is not None
    assert user["username"] == "alice"


def test_vault_validation_rejects_bad_type_and_oversize(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    register_user("bob", "secret123", db_path=db_path)
    bob = authenticate_user("bob", "secret123", db_path=db_path)
    assert bob is not None

    with pytest.raises(VaultValidationError):
        add_vault_image(bob["id"], "notes.txt", b"not an image", db_path=db_path)

    with pytest.raises(VaultValidationError):
        add_vault_image(bob["id"], "fake.png", b"not a real png", db_path=db_path)

    oversized = b"x" * (MAX_FILE_SIZE_BYTES + 1)
    with pytest.raises(VaultValidationError):
        add_vault_image(bob["id"], "big.png", oversized, db_path=db_path)


def test_vault_encrypt_per_user_isolation_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    key = Fernet.generate_key()

    register_user("alice", "secret123", db_path=db_path)
    register_user("eve", "secret123", db_path=db_path)
    alice = authenticate_user("alice", "secret123", db_path=db_path)
    eve = authenticate_user("eve", "secret123", db_path=db_path)
    assert alice is not None and eve is not None

    raw = _make_png_bytes()
    rec = add_vault_image(alice["id"], "sample.png", raw, db_path=db_path, fernet_key=key)

    assert len(rec["sha256"]) == 64
    assert len(rec["phash64"]) == 16
    assert rec["uploaded_at"]

    # Owner can list and decrypt
    assert len(list_vault_images(alice["id"], db_path=db_path)) == 1
    assert get_vault_image_bytes(alice["id"], rec["image_id"], db_path=db_path, fernet_key=key) == raw

    # Other user cannot list, decrypt, or delete
    assert list_vault_images(eve["id"], db_path=db_path) == []
    assert get_vault_image_bytes(eve["id"], rec["image_id"], db_path=db_path, fernet_key=key) is None
    assert not delete_vault_image(eve["id"], rec["image_id"], db_path=db_path)

    # Owner can delete
    assert delete_vault_image(alice["id"], rec["image_id"], db_path=db_path)
    assert list_vault_images(alice["id"], db_path=db_path) == []


@pytest.mark.slow
def test_vault_page_smoke() -> None:
    vault_page = Path(__file__).resolve().parent.parent / "pages" / "1_Vault.py"
    at = AppTest.from_file(str(vault_page))
    at.run(timeout=30)
    assert not at.exception
