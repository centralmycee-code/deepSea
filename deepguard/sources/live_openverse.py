"""Live Openverse public-licensed image search source (in-memory thumbnails only).

Privacy & storage guarantees:
- Only user-entered search keywords leave the machine (HTTPS GET to api.openverse.org).
- User vault/query images or hashes are NEVER uploaded.
- Thumbnails are downloaded to RAM only; original downloaded bytes are discarded immediately
  after computing SHA-256, 64-bit pHash, and an in-memory 96x96 preview thumbnail.
- Nothing is written to disk.
"""

from __future__ import annotations

import base64
import hashlib
import io
import time
from datetime import datetime, timezone

import imagehash
import requests
from PIL import Image

OPENVERSE_API_URL = "https://api.openverse.org/v1/images/"
OPENVERSE_LABEL = "LIVE (public licensed images)"
USER_AGENT = "DeepGuard-Educational-PDC/1.0 (+https://github.com/centralmycee-code/deepSea)"
MAX_PAGE_SIZE = 30
MAX_THUMB_BYTES = 5 * 1024 * 1024  # 5 MB ceiling for in-memory thumbnail fetch
DEFAULT_TIMEOUT_S = 8.0
MIN_REQUEST_INTERVAL_S = 0.20

_LAST_REQ_TS = 0.0


def _polite_wait(min_interval_s: float = MIN_REQUEST_INTERVAL_S) -> None:
    global _LAST_REQ_TS
    if min_interval_s <= 0:
        return
    elapsed = time.monotonic() - _LAST_REQ_TS
    if elapsed < min_interval_s:
        time.sleep(min_interval_s - elapsed)
    _LAST_REQ_TS = time.monotonic()


def _headers() -> dict[str, str]:
    return {
        "User-Agent": USER_AGENT,
        "Accept": "application/json, image/*;q=0.8",
    }


def discover_openverse_candidates(
    keywords: str,
    page_size: int = 12,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    session: requests.Session | None = None,
) -> dict:
    """Query Openverse by keyword (page_size <= 30) and return candidate URL descriptors.

    Never raises on network/offline failure: returns ``status='inaccessible'`` with a clear
    reason so offline demos continue smoothly.
    """
    clean_kw = (keywords or "").strip()
    if not clean_kw:
        return {
            "status": "error",
            "reason": "Enter at least one search keyword for Openverse.",
            "label": OPENVERSE_LABEL,
            "candidates": [],
        }

    clamped_size = max(1, min(int(page_size), MAX_PAGE_SIZE))
    http = session or requests
    _polite_wait(min_interval_s)

    try:
        resp = http.get(
            OPENVERSE_API_URL,
            params={"q": clean_kw, "page_size": clamped_size},
            headers=_headers(),
            timeout=timeout,
        )
    except requests.RequestException as exc:
        return {
            "status": "inaccessible",
            "reason": f"Openverse unreachable / offline ({exc.__class__.__name__}: {exc})",
            "label": OPENVERSE_LABEL,
            "candidates": [],
        }

    if resp.status_code == 429:
        return {
            "status": "inaccessible",
            "reason": "Openverse rate limit reached (HTTP 429). Try again shortly.",
            "label": OPENVERSE_LABEL,
            "candidates": [],
        }
    if resp.status_code >= 400:
        return {
            "status": "inaccessible",
            "reason": f"Openverse returned HTTP {resp.status_code}.",
            "label": OPENVERSE_LABEL,
            "candidates": [],
        }

    try:
        payload = resp.json()
    except ValueError as exc:
        return {
            "status": "inaccessible",
            "reason": f"Invalid JSON from Openverse: {exc}",
            "label": OPENVERSE_LABEL,
            "candidates": [],
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    candidates: list[dict] = []
    for idx, item in enumerate((payload.get("results") or [])[:MAX_PAGE_SIZE]):
        item_id = str(item.get("id") or f"ov_{idx:02d}")
        thumb_url = str(item.get("thumbnail") or item.get("url") or "").strip()
        landing_url = str(
            item.get("foreign_landing_url") or item.get("url") or thumb_url
        ).strip()
        if not thumb_url.startswith(("http://", "https://")):
            continue

        lic = str(item.get("license") or "unknown").strip()
        lic_ver = str(item.get("license_version") or "").strip()
        license_str = f"{lic} {lic_ver}".strip()
        creator = str(item.get("creator") or "unknown").strip()

        candidates.append({
            "rel": f"live_openverse/{item_id}",
            "source_category": "live_openverse",
            "source_label": OPENVERSE_LABEL,
            "simulated": False,
            "is_remote": True,
            "fetch_kind": "openverse",
            "fetch_url": thumb_url,
            "ref_type": "url",
            "source_ref": landing_url,
            "license": license_str,
            "creator": creator,
            "title": str(item.get("title") or "")[:120],
            "collected_at": now_iso,
        })

    return {
        "status": "ok",
        "reason": "",
        "label": OPENVERSE_LABEL,
        "keywords": clean_kw,
        "page_size": clamped_size,
        "candidates": candidates,
    }


def _read_bounded_bytes(resp: requests.Response, max_bytes: int = MAX_THUMB_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_content(chunk_size=32768):
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Remote image exceeds {max_bytes // (1024 * 1024)} MB limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_openverse_thumbnail_in_memory(
    fetch_url: str,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = 0.08,
    preview_px: int = 96,
    session: requests.Session | None = None,
) -> dict:
    """Download a thumbnail into RAM only, compute SHA-256 + pHash + tiny preview, discard original."""
    _polite_wait(min_interval_s)
    http = session or requests
    try:
        resp = http.get(
            fetch_url,
            headers={"User-Agent": USER_AGENT, "Accept": "image/*"},
            timeout=timeout,
            stream=True,
        )
        try:
            if resp.status_code >= 400:
                return {"ok": False, "reason": f"HTTP {resp.status_code}"}
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and not ctype.startswith("image/"):
                return {"ok": False, "reason": f"Non-image Content-Type '{ctype}'"}
            raw_bytes = _read_bounded_bytes(resp, MAX_THUMB_BYTES)
        finally:
            resp.close()
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "reason": f"{exc.__class__.__name__}: {exc}"}

    if not raw_bytes:
        return {"ok": False, "reason": "Empty image response"}

    try:
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            phash64 = str(imagehash.phash(rgb, hash_size=8))
            thumb = rgb.copy()
            thumb.thumbnail((preview_px, preview_px))
            tbuf = io.BytesIO()
            thumb.save(tbuf, format="JPEG", quality=75)
            thumb_b64 = base64.b64encode(tbuf.getvalue()).decode("ascii")
    except Exception as exc:
        return {"ok": False, "reason": f"Image decode failed: {exc}"}
    finally:
        del raw_bytes

    return {
        "ok": True,
        "reason": "",
        "sha256": sha256,
        "phash64": phash64,
        "thumbnail_b64_jpeg": thumb_b64,
    }


def search_openverse_in_memory(
    keywords: str,
    page_size: int = 10,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = 0.08,
    session: requests.Session | None = None,
) -> dict:
    """Convenience wrapper: discover Openverse URLs and fingerprint thumbnails in RAM only."""
    disc = discover_openverse_candidates(
        keywords, page_size=page_size, timeout=timeout, min_interval_s=min_interval_s, session=session
    )
    if disc["status"] != "ok":
        return disc

    enriched = []
    for cand in disc["candidates"]:
        fp = fetch_openverse_thumbnail_in_memory(
            cand["fetch_url"], timeout=timeout, min_interval_s=min_interval_s, session=session
        )
        item = dict(cand)
        if fp["ok"]:
            item.update(
                fetch_status="ok",
                sha256=fp["sha256"],
                phash64=fp["phash64"],
                thumbnail_b64_jpeg=fp["thumbnail_b64_jpeg"],
            )
        else:
            item.update(fetch_status="inaccessible", reason=fp["reason"], sha256=None, phash64=None)
        enriched.append(item)

    disc["candidates"] = enriched
    return disc
