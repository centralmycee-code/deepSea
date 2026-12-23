"""Fast regression guards for Streamlit width= compatibility and mandatory FERNET_KEY."""

from __future__ import annotations

import ast
import io
import re
from pathlib import Path

import pytest
from PIL import Image

from deepguard.auth import authenticate_user, register_user
from deepguard.vault import (
    VaultKeyMissingError,
    add_vault_image,
    get_fernet,
    has_fernet_key,
    list_vault_images,
)

ROOT = Path(__file__).resolve().parent.parent


def test_no_string_width_anywhere_in_pages_or_ui() -> None:
    """Fail if width= is passed a string (e.g. width='stretch') in pages/, app.py, or ui.py."""
    pages_dir = ROOT / "pages"
    page_files = sorted(pages_dir.glob("*.py"))
    assert page_files, "Expected Streamlit pages under pages/"

    targets = [*page_files, ROOT / "app.py", ROOT / "deepguard" / "ui.py"]
    offenders: list[str] = []

    for path in targets:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg != "width":
                    continue
                if isinstance(kw.value, ast.JoinedStr) or (
                    isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                ):
                    offenders.append(f"{path.relative_to(ROOT)}:{kw.lineno} ({ast.unparse(kw)})")

        if path.parent == pages_dir:
            for m in re.finditer(r"""\bwidth\s*=\s*['"][^'"]*['"]""", src):
                line_no = src[: m.start()].count("\n") + 1
                offenders.append(f"{path.relative_to(ROOT)}:{line_no} ({m.group(0)})")

    assert not offenders, f"Forbidden string width= found (use use_container_width=True): {offenders}"


def test_uploads_and_fernet_fail_without_configured_key(tmp_path: Path, monkeypatch) -> None:
    """Verify ephemeral fallback key is gone: missing FERNET_KEY raises VaultKeyMissingError."""
    monkeypatch.delenv("DEEPGUARD_FERNET_KEY", raising=False)
    monkeypatch.delenv("FERNET_KEY", raising=False)

    import streamlit as st

    monkeypatch.setattr(st, "secrets", {})

    assert not has_fernet_key()
    with pytest.raises(VaultKeyMissingError):
        get_fernet()

    db_path = tmp_path / "nokey.db"
    register_user("alice", "secret123", db_path=db_path)
    alice = authenticate_user("alice", "secret123", db_path=db_path)
    assert alice is not None

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")

    with pytest.raises(VaultKeyMissingError):
        add_vault_image(alice["id"], "photo.png", buf.getvalue(), db_path=db_path)

    assert list_vault_images(alice["id"], db_path=db_path) == []
