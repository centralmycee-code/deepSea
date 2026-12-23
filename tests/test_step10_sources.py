"""Fast tests for Step 10 sources: Wikimedia Commons (10a) and reverse-image consent gate (10b/10c)."""

from __future__ import annotations

import io
import socket
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from PIL import Image

from deepguard.audit import list_records
from deepguard.auth import authenticate_user, register_user
from deepguard.sources.live_wikimedia import (
    MAX_RESULTS,
    WIKIMEDIA_LABEL,
    discover_wikimedia_candidates,
    fetch_wikimedia_thumbnail_in_memory,
    get_user_agent,
)
from deepguard.sources.reverse_image import (
    REVERSE_IMAGE_LABEL,
    ReverseImageConsentError,
    discover_reverse_image_candidates,
)
from deepguard.vault import add_vault_image, set_vault_image_public_test_mark


def _png_bytes(color: tuple[int, int, int] = (40, 120, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResp:
    def __init__(self, status_code: int = 200, json_data=None, body: bytes = b"", headers=None):
        self.status_code = status_code
        self._json = json_data
        self._body = body
        self.headers = headers or {}

    def json(self):
        return self._json

    def iter_content(self, chunk_size: int = 32768):
        yield self._body

    def close(self) -> None:
        return None


def test_reverse_image_refuses_without_consent_and_blocks_private_vault_images(
    tmp_path: Path, monkeypatch
) -> None:
    db = tmp_path / "vault_rev.db"
    key = Fernet.generate_key()
    register_user("alice", "secret123", db_path=db)
    alice = authenticate_user("alice", "secret123", db_path=db)
    assert alice is not None

    raw = _png_bytes()
    # Vault image uploaded with default is_public_test_image=False (PRIVATE)
    priv_rec = add_vault_image(alice["id"], "private_photo.png", raw, db_path=db, fernet_key=key)
    assert priv_rec["is_public_test_image"] is False

    class _ExplodingSession:
        def post(self, *a, **kw):
            raise AssertionError("Network must NEVER be called without mark + consent!")

        def get(self, *a, **kw):
            raise AssertionError("Network must NEVER be called without mark + consent!")

    sess = _ExplodingSession()

    # 1. Refuses when consent_confirmed=False
    with pytest.raises(ReverseImageConsentError):
        discover_reverse_image_candidates(
            raw,
            image_id="test-img-1",
            is_marked_public_test=True,
            consent_confirmed=False,
            user="alice",
            session=sess,
            db_path=db,
        )

    # 2. Refuses when is_marked_public_test=False even if consent_confirmed=True
    with pytest.raises(ReverseImageConsentError):
        discover_reverse_image_candidates(
            raw,
            image_id="test-img-1",
            is_marked_public_test=False,
            consent_confirmed=True,
            user="alice",
            session=sess,
            db_path=db,
        )

    # 3. Hard-refuses a PRIVATE vault image even if caller passes is_marked_public_test=True & consent_confirmed=True!
    with pytest.raises(ReverseImageConsentError):
        discover_reverse_image_candidates(
            raw,
            image_id=priv_rec["image_id"],
            is_marked_public_test=True,
            consent_confirmed=True,
            user="alice",
            vault_user_id=alice["id"],
            vault_image_id=priv_rec["image_id"],
            session=sess,
            db_path=db,
        )

    # Verify zero reverse_image_consent audit events were written during refused attempts
    assert all(r["event"] != "reverse_image_consent" for r in list_records(db))

    # 4. Once owner explicitly marks the vault image 'test image, safe to share publicly' AND consents:
    #    with no API key configured, it logs reverse_image_consent (ID + provider only, no image/filename)
    #    and reports status='inaccessible' cleanly.
    monkeypatch.delenv("SERPAPI_KEY", raising=False)
    monkeypatch.delenv("DEEPGUARD_SERPAPI_KEY", raising=False)
    monkeypatch.delenv("BING_VISUAL_SEARCH_KEY", raising=False)
    monkeypatch.delenv("DEEPGUARD_BING_VISUAL_SEARCH_KEY", raising=False)

    set_vault_image_public_test_mark(alice["id"], priv_rec["image_id"], True, db_path=db)
    out = discover_reverse_image_candidates(
        raw,
        image_id=priv_rec["image_id"],
        is_marked_public_test=True,
        consent_confirmed=True,
        user="alice",
        vault_user_id=alice["id"],
        vault_image_id=priv_rec["image_id"],
        db_path=db,
    )
    assert out["status"] == "inaccessible" and out["label"] == REVERSE_IMAGE_LABEL
    consent_events = [r for r in list_records(db) if r["event"] == "reverse_image_consent"]
    assert len(consent_events) == 1
    assert priv_rec["image_id"] in consent_events[0]["details_json"]
    assert "private_photo" not in consent_events[0]["details_json"]

    # 5. With a configured Bing key + mocked provider response, parses candidate URLs without leaking secret
    monkeypatch.setenv("BING_VISUAL_SEARCH_KEY", "SUPER_SECRET_TEST_KEY_999")

    class _MockBingSession:
        def post(self, url, headers=None, files=None, timeout=None):
            assert headers["Ocp-Apim-Subscription-Key"] == "SUPER_SECRET_TEST_KEY_999"
            assert "image" in files
            return _FakeResp(
                200,
                json_data={
                    "tags": [
                        {
                            "actions": [
                                {
                                    "actionType": "VisualSearch",
                                    "data": {
                                        "value": [
                                            {
                                                "thumbnailUrl": "https://cdn.example.org/thumb1.jpg",
                                                "hostPageUrl": "https://example.org/post/1",
                                                "name": "Public Test Match",
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    ]
                },
            )

    pub_resolver = lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]  # noqa: E731
    ok_out = discover_reverse_image_candidates(
        raw,
        image_id=priv_rec["image_id"],
        is_marked_public_test=True,
        consent_confirmed=True,
        user="alice",
        vault_user_id=alice["id"],
        vault_image_id=priv_rec["image_id"],
        resolver=pub_resolver,
        session=_MockBingSession(),
        db_path=db,
    )
    assert ok_out["status"] == "ok" and len(ok_out["candidates"]) == 1
    assert ok_out["candidates"][0]["source_label"] == REVERSE_IMAGE_LABEL
    assert all("SUPER_SECRET_TEST_KEY_999" not in r["details_json"] for r in list_records(db))


def test_wikimedia_commons_discovery_and_in_memory_thumbnail(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    png = _png_bytes((200, 90, 40))

    class _MockWikiSession:
        def __init__(self) -> None:
            self.last_params = None
            self.last_ua = ""

        def get(self, url, params=None, headers=None, timeout=None, stream: bool = False):
            self.last_ua = (headers or {}).get("User-Agent", "")
            if params is not None:
                self.last_params = params
                return _FakeResp(
                    200,
                    json_data={
                        "query": {
                            "pages": {
                                "42": {
                                    "pageid": 42,
                                    "index": 1,
                                    "title": "File:Synthetic_Test.png",
                                    "imageinfo": [
                                        {
                                            "thumburl": "https://upload.wikimedia.org/thumb/42.png",
                                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Synthetic_Test.png",
                                            "extmetadata": {
                                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                                "Artist": {"value": "<a href='#'>Bob</a>"},
                                            },
                                        }
                                    ],
                                }
                            }
                        }
                    },
                )
            return _FakeResp(200, body=png, headers={"Content-Type": "image/png"})

    assert "contact:" in get_user_agent() or "https://" in get_user_agent()
    sess = _MockWikiSession()
    disc = discover_wikimedia_candidates("geometric", limit=99, min_interval_s=0.0, session=sess)
    assert disc["status"] == "ok" and disc["label"] == WIKIMEDIA_LABEL
    assert sess.last_params["gsrnamespace"] == 6
    assert sess.last_params["gsrlimit"] == MAX_RESULTS
    assert "contact:" in sess.last_ua

    cand = disc["candidates"][0]
    assert cand["license"] == "CC BY-SA 4.0" and cand["creator"] == "Bob"
    fp = fetch_wikimedia_thumbnail_in_memory(cand["fetch_url"], min_interval_s=0.0, session=sess)
    assert fp["ok"] and len(fp["sha256"]) == 64 and len(fp["phash64"]) == 16
    assert list(tmp_path.iterdir()) == []  # zero disk writes
