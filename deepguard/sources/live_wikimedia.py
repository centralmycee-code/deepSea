"""Live Wikimedia Commons public media search source (in-memory thumbnails only).

Queries ``https://commons.wikimedia.org/w/api.php`` using ``action=query``,
``generator=search`` in Namespace 6 (``File:``), and ``prop=imageinfo`` with server
thumbnails (``iiurlwidth=256``) and ``extmetadata`` license fields.

Privacy & storage guarantees:
- Only user-entered search keywords leave the machine.
- Sends a Wikimedia-compliant ``User-Agent`` containing project URL and contact string.
- Enforces <= 30 results, timeouts, polite rate limiting, and clean offline handling.
- Downloads thumbnails to RAM only; keeps SHA-256, 64-bit pHash, tiny 96x96 preview,
  Commons description URL, and license; writes NO originals to disk.
- Label: ``"LIVE (Wikimedia Commons)"``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import time
from datetime import datetime, timezone

import imagehash
import requests
from PIL import Image

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
WIKIMEDIA_LABEL = "LIVE (Wikimedia Commons)"
DEFAULT_USER_AGENT = (
    "DeepGuard-Educational-PDC/1.0 "
    "(https://github.com/centralmycee-code/deepSea; contact: centralmycee@gmail.com) "
    "python-requests"
)
MAX_RESULTS = 30
MAX_THUMB_BYTES = 5 * 1024 * 1024  # 5 MB ceiling for in-memory thumbnail fetch
DEFAULT_TIMEOUT_S = 8.0
MIN_REQUEST_INTERVAL_S = 0.20
THUMB_WIDTH_PX = 256

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LAST_REQ_TS = 0.0


def get_user_agent() -> str:
    """Return a Wikimedia-policy-compliant User-Agent including a contact string."""
    custom = os.environ.get("DEEPGUARD_USER_AGENT", "").strip()
    return custom if custom else DEFAULT_USER_AGENT


def _polite_wait(min_interval_s: float = MIN_REQUEST_INTERVAL_S) -> None:
    global _LAST_REQ_TS
    if min_interval_s <= 0:
        return
    elapsed = time.monotonic() - _LAST_REQ_TS
    if elapsed < min_interval_s:
        time.sleep(min_interval_s - elapsed)
    _LAST_REQ_TS = time.monotonic()


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    return " ".join(_HTML_TAG_RE.sub(" ", str(raw)).split())[:120]


def discover_wikimedia_candidates(
    keywords: str,
    limit: int = 12,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    session: requests.Session | None = None,
) -> dict:
    """Search Wikimedia Commons File namespace (ns=6) by keyword (<= 30 results).

    Never raises when offline or rate-limited: returns ``status='inaccessible'`` with reason.
    """
    clean_kw = (keywords or "").strip()
    if not clean_kw:
        return {
            "status": "error",
            "reason": "Enter at least one search keyword for Wikimedia Commons.",
            "label": WIKIMEDIA_LABEL,
            "candidates": [],
        }

    clamped_limit = max(1, min(int(limit), MAX_RESULTS))
    http = session or requests
    _polite_wait(min_interval_s)

    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrnamespace": 6,  # File: namespace
        "gsrsearch": f"filetype:bitmap {clean_kw}",
        "gsrlimit": clamped_limit,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": THUMB_WIDTH_PX,
    }
    headers = {
        "User-Agent": get_user_agent(),
        "Accept": "application/json",
    }

    try:
        resp = http.get(WIKIMEDIA_API_URL, params=params, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        return {
            "status": "inaccessible",
            "reason": f"Wikimedia Commons unreachable / offline ({exc.__class__.__name__}: {exc})",
            "label": WIKIMEDIA_LABEL,
            "candidates": [],
        }

    if resp.status_code == 429:
        return {
            "status": "inaccessible",
            "reason": "Wikimedia Commons rate limit reached (HTTP 429).",
            "label": WIKIMEDIA_LABEL,
            "candidates": [],
        }
    if resp.status_code >= 400:
        return {
            "status": "inaccessible",
            "reason": f"Wikimedia Commons returned HTTP {resp.status_code}.",
            "label": WIKIMEDIA_LABEL,
            "candidates": [],
        }

    try:
        payload = resp.json()
    except ValueError as exc:
        return {
            "status": "inaccessible",
            "reason": f"Invalid JSON from Wikimedia Commons: {exc}",
            "label": WIKIMEDIA_LABEL,
            "candidates": [],
        }

    pages = ((payload.get("query") or {}).get("pages") or {})
    page_list = list(pages.values()) if isinstance(pages, dict) else list(pages)
    page_list.sort(key=lambda p: p.get("index", 9999))

    now_iso = datetime.now(timezone.utc).isoformat()
    candidates: list[dict] = []
    for idx, page in enumerate(page_list[:MAX_RESULTS]):
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        ii = infos[0]
        thumb_url = str(ii.get("thumburl") or ii.get("url") or "").strip()
        desc_url = str(ii.get("descriptionurl") or ii.get("url") or thumb_url).strip()
        if not thumb_url.startswith(("http://", "https://")):
            continue

        ext = ii.get("extmetadata") or {}
        lic = (
            _strip_html((ext.get("LicenseShortName") or {}).get("value"))
            or _strip_html((ext.get("UsageTerms") or {}).get("value"))
            or "unknown"
        )
        creator = _strip_html((ext.get("Artist") or {}).get("value")) or "Wikimedia contributor"
        page_id = str(page.get("pageid") or f"wm_{idx:02d}")
        title = str(page.get("title") or "")[:120]

        candidates.append({
            "rel": f"live_wikimedia/{page_id}",
            "source_category": "live_wikimedia",
            "source_label": WIKIMEDIA_LABEL,
            "simulated": False,
            "is_remote": True,
            "fetch_kind": "wikimedia",
            "fetch_url": thumb_url,
            "ref_type": "url",
            "source_ref": desc_url,
            "license": lic,
            "creator": creator,
            "title": title,
            "collected_at": now_iso,
        })

    return {
        "status": "ok",
        "reason": "",
        "label": WIKIMEDIA_LABEL,
        "keywords": clean_kw,
        "limit": clamped_limit,
        "candidates": candidates,
    }


def fetch_wikimedia_thumbnail_in_memory(
    fetch_url: str,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = 0.08,
    preview_px: int = 96,
    session: requests.Session | None = None,
) -> dict:
    """Download a Wikimedia thumbnail to RAM only, compute SHA-256 + pHash + tiny preview."""
    _polite_wait(min_interval_s)
    http = session or requests
    try:
        resp = http.get(
            fetch_url,
            headers={"User-Agent": get_user_agent(), "Accept": "image/*"},
            timeout=timeout,
            stream=True,
        )
        try:
            if resp.status_code >= 400:
                return {"ok": False, "reason": f"HTTP {resp.status_code}"}
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and not ctype.startswith("image/"):
                return {"ok": False, "reason": f"Non-image Content-Type '{ctype}'"}
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=32768):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_THUMB_BYTES:
                    return {"ok": False, "reason": "Thumbnail exceeds 5 MB limit"}
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)
        finally:
            resp.close()
    except requests.RequestException as exc:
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
