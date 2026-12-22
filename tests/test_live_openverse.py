"""Fast offline-safe tests for Openverse live public source (7a)."""

from __future__ import annotations

import io

import requests
from PIL import Image

from deepguard.sources.live_openverse import (
    MAX_PAGE_SIZE,
    OPENVERSE_LABEL,
    discover_openverse_candidates,
    search_openverse_in_memory,
)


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


class _FakeSession:
    def __init__(self, png_bytes: bytes, fail: bool = False):
        self.png_bytes = png_bytes
        self.fail = fail
        self.calls: list[tuple[str, dict | None]] = []

    def get(self, url: str, params=None, headers=None, timeout=None, stream: bool = False):
        self.calls.append((url, params))
        if self.fail:
            raise requests.ConnectionError("simulated offline")
        if params is not None:
            return _FakeResp(
                200,
                json_data={
                    "results": [
                        {
                            "id": "abc-123",
                            "thumbnail": "https://api.openverse.org/v1/ images/abc-123/thumb/".replace(" ", ""),
                            "foreign_landing_url": "https://example.org/photo/abc-123",
                            "license": "cc-by",
                            "license_version": "4.0",
                            "creator": "Alice",
                            "title": "Synthetic Geometric Art",
                        }
                    ]
                },
            )
        return _FakeResp(200, body=self.png_bytes, headers={"Content-Type": "image/png"})


def test_openverse_clamps_page_size_keeps_in_memory_and_handles_offline(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (30, 140, 220)).save(buf, format="PNG")
    sess = _FakeSession(buf.getvalue())

    out = search_openverse_in_memory("geometric pattern", page_size=99, min_interval_s=0.0, session=sess)
    assert out["status"] == "ok" and out["label"] == OPENVERSE_LABEL
    assert sess.calls[0][1]["page_size"] == MAX_PAGE_SIZE
    assert len(out["candidates"]) == 1
    cand = out["candidates"][0]
    assert cand["source_label"] == OPENVERSE_LABEL and not cand["simulated"]
    assert cand["license"] == "cc-by 4.0" and cand["creator"] == "Alice"
    assert len(cand["sha256"]) == 64 and len(cand["phash64"]) == 16 and cand["thumbnail_b64_jpeg"]
    # Verify nothing was written to disk
    assert list(tmp_path.iterdir()) == []

    offline = discover_openverse_candidates("pattern", min_interval_s=0.0, session=_FakeSession(b"", fail=True))
    assert offline["status"] == "inaccessible" and "offline" in offline["reason"].lower()
