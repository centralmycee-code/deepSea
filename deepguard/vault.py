"""Encrypted digital image vault with SHA-256 and 64-bit pHash indexing."""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import imagehash
from cryptography.fernet import Fernet
from PIL import Image, UnidentifiedImageError

from deepguard.audit import append_event, username_for
from deepguard.db import get_connection, init_db

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

_FALLBACK_FERNET_KEY: bytes | None = None


class VaultValidationError(ValueError):
    """Raised when an uploaded image fails type or size validation."""


def get_fernet(fernet_key: str | bytes | None = None) -> Fernet:
    """Return a Fernet cipher using explicit key, env var, st.secrets, or ephemeral fallback."""
    global _FALLBACK_FERNET_KEY

    if fernet_key is not None:
        key_bytes = fernet_key.encode("utf-8") if isinstance(fernet_key, str) else fernet_key
        return Fernet(key_bytes)

    env_key = os.environ.get("DEEPGUARD_FERNET_KEY")
    if env_key:
        return Fernet(env_key.encode("utf-8"))

    try:
        import streamlit as st

        secret_key = st.secrets.get("FERNET_KEY")
        if secret_key:
            return Fernet(str(secret_key).encode("utf-8"))
    except Exception:
        pass

    if _FALLBACK_FERNET_KEY is None:
        _FALLBACK_FERNET_KEY = Fernet.generate_key()
    return Fernet(_FALLBACK_FERNET_KEY)


def validate_image_file(filename: str, raw_bytes: bytes) -> str:
    """Validate extension, file size, and image headers; return canonical PIL format."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VaultValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    if not raw_bytes:
        raise VaultValidationError("Uploaded file is empty.")

    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise VaultValidationError(
            f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
    except (UnidentifiedImageError, OSError) as exc:
        raise VaultValidationError("File is not a valid image.") from exc

    if fmt not in ALLOWED_FORMATS:
        raise VaultValidationError(
            f"Unsupported image format '{fmt}'. Allowed: {', '.join(sorted(ALLOWED_FORMATS))}."
        )
    return fmt


def compute_sha256(raw_bytes: bytes) -> str:
    """Return hex SHA-256 digest of raw image bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_phash64(raw_bytes: bytes) -> str:
    """Return 16-character hex 64-bit perceptual hash (8x8 DCT pHash)."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        ph = imagehash.phash(rgb, hash_size=8)
    return str(ph)


def add_vault_image(
    user_id: int,
    filename: str,
    raw_bytes: bytes,
    db_path: Path | str | None = None,
    fernet_key: str | bytes | None = None,
    is_public_test_image: bool = False,
) -> dict:
    """Validate, fingerprint, Fernet-encrypt, and store an image for user_id."""
    fmt = validate_image_file(filename, raw_bytes)
    sha256 = compute_sha256(raw_bytes)
    phash64 = compute_phash64(raw_bytes)
    cipher = get_fernet(fernet_key)
    encrypted_blob = cipher.encrypt(raw_bytes)

    image_id = str(uuid.uuid4())
    uploaded_at = datetime.now(timezone.utc).isoformat()
    safe_name = Path(filename).name

    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO vault_images (
                image_id, user_id, filename, mime_format, size_bytes,
                sha256, phash64, encrypted_blob, uploaded_at, is_public_test_image
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                image_id,
                user_id,
                safe_name,
                fmt,
                len(raw_bytes),
                sha256,
                phash64,
                encrypted_blob,
                uploaded_at,
                1 if is_public_test_image else 0,
            ),
        )

    append_event(
        username_for(user_id, db_path),
        "upload",
        {"user_id": user_id, "image_id": image_id, "sha256": sha256,
         "phash64": phash64, "size_bytes": len(raw_bytes),
         "is_public_test_image": bool(is_public_test_image)},
        db_path=db_path,
    )

    return {
        "image_id": image_id,
        "user_id": user_id,
        "filename": safe_name,
        "mime_format": fmt,
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "phash64": phash64,
        "uploaded_at": uploaded_at,
        "is_public_test_image": bool(is_public_test_image),
    }


def list_vault_images(user_id: int, db_path: Path | str | None = None) -> list[dict]:
    """List vault metadata records owned by user_id (excluding encrypted blobs)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT image_id, user_id, filename, mime_format, size_bytes,
                   sha256, phash64, uploaded_at, is_public_test_image
            FROM vault_images
            WHERE user_id = ?
            ORDER BY uploaded_at DESC;
            """,
            (user_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["is_public_test_image"] = bool(d.get("is_public_test_image", 0))
        out.append(d)
    return out


def is_vault_image_public_test(
    user_id: int,
    image_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Return True iff image_id belongs to user_id and is explicitly marked safe to share publicly."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT is_public_test_image FROM vault_images WHERE image_id = ? AND user_id = ?;",
            (image_id, user_id),
        ).fetchone()
    return bool(row and row["is_public_test_image"])


def set_vault_image_public_test_mark(
    user_id: int,
    image_id: str,
    is_public_test_image: bool,
    db_path: Path | str | None = None,
) -> bool:
    """Update the 'test image, safe to share publicly' flag for a user's vault image."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE vault_images SET is_public_test_image = ? WHERE image_id = ? AND user_id = ?;",
            (1 if is_public_test_image else 0, image_id, user_id),
        )
        updated = cur.rowcount > 0
    if updated:
        append_event(
            username_for(user_id, db_path),
            "vault_public_test_mark",
            {"user_id": user_id, "image_id": image_id, "is_public_test_image": bool(is_public_test_image)},
            db_path=db_path,
        )
    return updated


def get_vault_image_bytes(
    user_id: int,
    image_id: str,
    db_path: Path | str | None = None,
    fernet_key: str | bytes | None = None,
) -> bytes | None:
    """Decrypt and return original image bytes only if owned by user_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT encrypted_blob
            FROM vault_images
            WHERE image_id = ? AND user_id = ?;
            """,
            (image_id, user_id),
        ).fetchone()
    if row is None:
        return None
    cipher = get_fernet(fernet_key)
    return cipher.decrypt(bytes(row["encrypted_blob"]))


def delete_vault_image(
    user_id: int,
    image_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Delete a vault image and its metadata if owned by user_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT sha256 FROM vault_images WHERE image_id = ? AND user_id = ?;",
            (image_id, user_id),
        ).fetchone()
        cur = conn.execute(
            "DELETE FROM vault_images WHERE image_id = ? AND user_id = ?;",
            (image_id, user_id),
        )
        deleted = cur.rowcount > 0
    if deleted:
        append_event(
            username_for(user_id, db_path),
            "delete",
            {"user_id": user_id, "image_id": image_id, "sha256": row["sha256"] if row else None},
            db_path=db_path,
        )
    return deleted
