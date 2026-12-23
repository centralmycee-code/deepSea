"""Consented reverse-image search source (OFF by default; public test images only).

Strict privacy & consent guarantees:
- OFF by default in every scan workflow.
- Allowed ONLY for images explicitly marked ``"test image, safe to share publicly"``
  accompanied by an explicit scan-time user consent checkbox.
- Vault images that lack ``is_public_test_image == True`` in SQLite are HARD-REFUSED
  even if a caller passes ``consent_confirmed=True``.
- Reads provider API key from environment / ``st.secrets`` (``BING_VISUAL_SEARCH_KEY`` or
  ``SERPAPI_KEY``). Secrets are NEVER logged, audited, or included in error strings.
- Sends the image to the configured provider ONLY after consent passes, and writes an
  audit event ``reverse_image_consent`` recording ONLY ``image_id`` and ``provider``
  (never image bytes, filenames, or API keys).
- Parses returned page & image URLs, validates public HTTP/HTTPS targets (SSRF guard),
  and feeds them into the existing worker pipeline (fingerprinted in RAM only, zero
  originals kept on disk).
- If no API key is configured or the provider request fails, reports ``inaccessible``.
- Label: ``"LIVE (reverse-image search, consented test image)"``.
"""

from __future__ import annotations

import hashlib
import io
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

from deepguard.audit import append_event
from deepguard.sources.authorized_url import (
    SSRFBlockedError,
    fetch_authorized_image_in_memory,
    validate_public_http_url,
)
from deepguard.vault import is_vault_image_public_test

REVERSE_IMAGE_LABEL = "LIVE (reverse-image search, consented test image)"
BING_ENDPOINT_DEFAULT = "https://api.bing.microsoft.com/v7.0/images/visualsearch"
SERPAPI_UPLOAD_URL = "https://serpapi.com/image"
SERPAPI_SEARCH_URL = "https://serpapi.com/search.json"
USER_AGENT = "DeepGuard-Educational-PDC/1.0 (+https://github.com/centralmycee-code/deepSea)"
MAX_RESULTS = 30
MAX_UPLOAD_JPEG_BYTES = 400 * 1024  # < 500 KB SerpApi multipart limit
DEFAULT_TIMEOUT_S = 12.0


class ReverseImageConsentError(PermissionError):
    """Raised when reverse-image search is attempted without public-test mark or consent."""


def _read_secret_or_env(*names: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    try:
        import streamlit as st

        for name in names:
            val = str(st.secrets.get(name, "")).strip()
            if val:
                return val
    except Exception:
        pass
    return ""


def resolve_reverse_image_provider(preferred: str | None = None) -> tuple[str, str]:
    """Return ``(provider_name, secret_api_key)`` without logging or exposing the key."""
    bing_key = _read_secret_or_env("DEEPGUARD_BING_VISUAL_SEARCH_KEY", "BING_VISUAL_SEARCH_KEY")
    serp_key = _read_secret_or_env("DEEPGUARD_SERPAPI_KEY", "SERPAPI_KEY")
    pref = (preferred or _read_secret_or_env("REVERSE_IMAGE_PROVIDER")).strip().lower()

    if pref == "bing" or (not pref and bing_key and not serp_key):
        return ("bing_visual_search", bing_key) if bing_key else ("bing_visual_search", "")
    if pref == "serpapi" or serp_key:
        return ("serpapi_google_lens", serp_key) if serp_key else ("serpapi_google_lens", "")
    if bing_key:
        return "bing_visual_search", bing_key
    return "unconfigured", ""


def _scrub_secret(text: str, secret: str) -> str:
    if not secret or not text:
        return text
    return text.replace(secret, "***REDACTED***")


def _prepare_upload_jpeg(image_bytes: bytes) -> bytes:
    """Re-encode consented test image in RAM to a compact JPEG (< 400 KB) with EXIF stripped."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((1024, 1024))
        for quality in (85, 70, 55):
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            if len(data) <= MAX_UPLOAD_JPEG_BYTES:
                return data
        rgb.thumbnail((512, 512))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=55)
        return buf.getvalue()


def _query_bing_visual_search(
    jpeg_bytes: bytes,
    api_key: str,
    timeout: float,
    session: requests.Session | None,
) -> list[tuple[str, str, str]]:
    """Upload consented test JPEG to Bing Visual Search v7; return [(img_url, page_url, title)]."""
    endpoint = _read_secret_or_env("BING_VISUAL_SEARCH_ENDPOINT") or BING_ENDPOINT_DEFAULT
    http = session or requests
    resp = http.post(
        endpoint,
        headers={"Ocp-Apim-Subscription-Key": api_key, "User-Agent": USER_AGENT},
        files={"image": ("consented_test.jpg", jpeg_bytes, "image/jpeg")},
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise OSError(f"Bing Visual Search HTTP {resp.status_code}")

    payload = resp.json()
    matches: list[tuple[str, str, str]] = []
    for tag in payload.get("tags") or []:
        for action in tag.get("actions") or []:
            if action.get("actionType") not in {"VisualSearch", "PagesIncluding", "ImageResults"}:
                continue
            vals = ((action.get("data") or {}).get("value")) or []
            for item in vals:
                img_u = str(item.get("thumbnailUrl") or item.get("contentUrl") or "").strip()
                page_u = str(item.get("hostPageUrl") or img_u).strip()
                title = str(item.get("name") or "")[:120]
                if img_u.startswith(("http://", "https://")):
                    matches.append((img_u, page_u, title))
    return matches


def _query_serpapi_google_lens(
    jpeg_bytes: bytes,
    api_key: str,
    timeout: float,
    session: requests.Session | None,
) -> list[tuple[str, str, str]]:
    """Upload consented test JPEG via SerpApi Image API, then query Google Lens."""
    http = session or requests
    up_resp = http.post(
        SERPAPI_UPLOAD_URL,
        data={"api_key": api_key},
        files={"image": ("consented_test.jpg", jpeg_bytes, "image/jpeg")},
        headers={"User-Agent": USER_AGENT},
        timeout=timeout,
    )
    if up_resp.status_code >= 400:
        raise OSError(f"SerpApi image upload HTTP {up_resp.status_code}")
    image_token = str((up_resp.json() or {}).get("image_id") or "").strip()
    if not image_token:
        raise OSError("SerpApi upload response did not contain image_id.")

    srch_resp = http.get(
        SERPAPI_SEARCH_URL,
        params={"engine": "google_lens", "image_id": image_token, "api_key": api_key},
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout=timeout,
    )
    if srch_resp.status_code >= 400:
        raise OSError(f"SerpApi google_lens HTTP {srch_resp.status_code}")

    payload = srch_resp.json()
    matches: list[tuple[str, str, str]] = []
    for bucket in ("visual_matches", "image_results", "inline_images"):
        for item in payload.get(bucket) or []:
            img_u = str(item.get("thumbnail") or item.get("original") or item.get("image") or "").strip()
            page_u = str(item.get("link") or item.get("source") or img_u).strip()
            title = str(item.get("title") or "")[:120]
            if img_u.startswith(("http://", "https://")):
                matches.append((img_u, page_u, title))
    return matches


def discover_reverse_image_candidates(
    image_bytes: bytes,
    image_id: str,
    is_marked_public_test: bool,
    consent_confirmed: bool,
    user: str = "anonymous",
    vault_user_id: int | None = None,
    vault_image_id: str | None = None,
    preferred_provider: str | None = None,
    max_results: int = 20,
    timeout: float = DEFAULT_TIMEOUT_S,
    resolver=None,
    session: requests.Session | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Enforce public-test mark + explicit consent, log audit event, and query provider."""
    # 1. Hard vault-level check: never allow vault images lacking is_public_test_image in DB
    if vault_image_id is not None:
        if vault_user_id is None or not is_vault_image_public_test(
            vault_user_id, vault_image_id, db_path=db_path
        ):
            raise ReverseImageConsentError(
                "Reverse-image search blocked: this vault image is NOT marked "
                "'test image, safe to share publicly' in your Vault."
            )

    # 2. Hard public-test mark + scan-time consent checkbox check
    if not is_marked_public_test:
        raise ReverseImageConsentError(
            "Reverse-image search blocked: image must be marked 'test image, safe to share publicly'."
        )
    if not consent_confirmed:
        raise ReverseImageConsentError(
            "Reverse-image search blocked: explicit user consent checkbox is required before sending "
            "a test image to an external provider."
        )
    if not image_bytes:
        raise ValueError("Empty query image bytes.")

    provider_name, api_key = resolve_reverse_image_provider(preferred_provider)

    # 3. Record consent audit event (ONLY image_id and provider name — NEVER image bytes or key)
    append_event(
        user,
        "reverse_image_consent",
        {
            "image_id": str(image_id),
            "provider": provider_name,
            "consented": True,
            "public_test_image": True,
        },
        db_path=db_path,
    )

    if not api_key or provider_name == "unconfigured":
        return {
            "status": "inaccessible",
            "reason": (
                "No reverse-image API key configured (set SERPAPI_KEY or BING_VISUAL_SEARCH_KEY "
                "in environment or .streamlit/secrets.toml)."
            ),
            "label": REVERSE_IMAGE_LABEL,
            "provider": provider_name,
            "candidates": [],
        }

    try:
        upload_jpeg = _prepare_upload_jpeg(image_bytes)
        if provider_name == "bing_visual_search":
            raw_matches = _query_bing_visual_search(upload_jpeg, api_key, timeout=timeout, session=session)
        else:
            raw_matches = _query_serpapi_google_lens(upload_jpeg, api_key, timeout=timeout, session=session)
    except Exception as exc:
        safe_msg = _scrub_secret(f"{exc.__class__.__name__}: {exc}", api_key)
        return {
            "status": "inaccessible",
            "reason": f"Reverse-image provider '{provider_name}' call failed ({safe_msg})",
            "label": REVERSE_IMAGE_LABEL,
            "provider": provider_name,
            "candidates": [],
        }

    clamped = max(1, min(int(max_results), MAX_RESULTS))
    now_iso = datetime.now(timezone.utc).isoformat()
    seen_urls: set[str] = set()
    candidates: list[dict] = []

    for idx, (img_u, page_u, title) in enumerate(raw_matches):
        if img_u in seen_urls:
            continue
        try:
            if resolver is not None:
                valid_u, host = validate_public_http_url(img_u, resolver=resolver)
            else:
                valid_u, host = validate_public_http_url(img_u)
        except (SSRFBlockedError, OSError):
            continue
        seen_urls.add(img_u)
        short_h = hashlib.sha256(valid_u.encode("utf-8")).hexdigest()[:12]
        candidates.append({
            "rel": f"reverse_image/{provider_name}_{idx:02d}_{short_h}",
            "source_category": "reverse_image",
            "source_label": REVERSE_IMAGE_LABEL,
            "simulated": False,
            "is_remote": True,
            "fetch_kind": "reverse_image",
            "fetch_url": valid_u,
            "allowed_host": host or (urlparse(valid_u).hostname or "").lower(),
            "ref_type": "url",
            "source_ref": page_u,
            "provider": provider_name,
            "title": title,
            "collected_at": now_iso,
        })
        if len(candidates) >= clamped:
            break

    return {
        "status": "ok",
        "reason": "",
        "label": REVERSE_IMAGE_LABEL,
        "provider": provider_name,
        "candidates": candidates,
    }


def fetch_reverse_candidate_in_memory(
    fetch_url: str,
    allowed_host: str | None = None,
    timeout: float = 8.0,
    session: requests.Session | None = None,
) -> dict:
    """Fetch a reverse-image candidate URL in RAM only (SSRF + 5 MB + bomb guard; no originals)."""
    return fetch_authorized_image_in_memory(
        fetch_url,
        allowed_host=allowed_host,
        timeout=timeout,
        min_interval_s=0.10,
        session=session,
    )
