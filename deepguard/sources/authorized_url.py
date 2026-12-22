"""Authorized live website image discovery & in-memory fingerprinting with SSRF protection.

Security & compliance controls:
- Requires explicit user confirmation ("I own or am authorized to scan this site");
  blocks execution otherwise and records an audit event.
- Schemes restricted strictly to ``http`` and ``https``.
- SSRF guard resolves DNS via ``socket.getaddrinfo`` and refuses localhost, loopback,
  private (RFC 1918 / RFC 4193), link-local (169.254.0.0/16, fe80::/10), multicast,
  reserved, unspecified, CGNAT (100.64.0.0/10), and ``.onion`` / ``.local`` hosts.
  Redirects are followed manually (max 3 hops) with full SSRF re-validation on each hop.
- Respects ``robots.txt`` for both the page URL and every image URL.
- Same-domain ``<img>`` sources only, max 30 images per page, max 5 MB per image,
  ``Content-Type`` must start with ``image/``, and Pillow decompression-bomb limit
  is enforced (``MAX_IMAGE_PIXELS = 25_000_000``).
- Keeps NO originals on disk; unreachable or refused URLs are reported as ``inaccessible``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import ipaddress
import socket
import time
import urllib.robotparser
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import imagehash
import requests
from PIL import Image

from deepguard.audit import append_event

AUTHORIZED_URL_LABEL = "LIVE (authorized website)"
USER_AGENT = "DeepGuard-Educational-PDC/1.0 (+https://github.com/centralmycee-code/deepSea)"
MAX_IMAGES_PER_PAGE = 30
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_HTML_BYTES = 2 * 1024 * 1024   # 2 MB HTML cap
MAX_IMAGE_PIXELS = 25_000_000      # Strict Pillow decompression-bomb ceiling (25 MP)
DEFAULT_TIMEOUT_S = 8.0
MIN_REQUEST_INTERVAL_S = 0.20
MAX_REDIRECTS = 3

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".onion")
_LAST_REQ_TS = 0.0


class AuthorizationRequiredError(PermissionError):
    """Raised when the user has not confirmed ownership/authorization to scan."""


class SSRFBlockedError(ValueError):
    """Raised when a URL targets a forbidden scheme, hostname, or non-public IP."""


class _ImgExtractor(HTMLParser):
    """Extract <img src="..."> attributes from an HTML page."""

    def __init__(self) -> None:
        super().__init__()
        self.srcs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "img":
            return
        for k, v in attrs:
            if k.lower() == "src" and v and v.strip():
                self.srcs.append(v.strip())


def _polite_wait(min_interval_s: float = MIN_REQUEST_INTERVAL_S) -> None:
    global _LAST_REQ_TS
    if min_interval_s <= 0:
        return
    elapsed = time.monotonic() - _LAST_REQ_TS
    if elapsed < min_interval_s:
        time.sleep(min_interval_s - elapsed)
    _LAST_REQ_TS = time.monotonic()


def _check_ip_is_public(ip_str: str) -> None:
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or (isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NET)
        or not addr.is_global
    ):
        raise SSRFBlockedError(f"Refused non-public IP address '{addr}' (SSRF protection).")


def validate_public_http_url(
    url: str,
    resolver=socket.getaddrinfo,
) -> tuple[str, str]:
    """Validate scheme, hostname, and every DNS-resolved IP. Returns ``(clean_url, hostname)``."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise SSRFBlockedError(f"Refused URL scheme '{scheme or 'empty'}' (only http/https allowed).")

    if parsed.username or parsed.password:
        raise SSRFBlockedError("Refused URL containing embedded credentials.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise SSRFBlockedError("URL has no hostname.")

    if host == "localhost" or host.endswith(_FORBIDDEN_HOST_SUFFIXES):
        raise SSRFBlockedError(f"Refused restricted hostname '{host}' (SSRF protection).")

    # Literal IP check first
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        _check_ip_is_public(host)
        return raw, host

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise OSError(f"DNS resolution failed for '{host}': {exc}") from exc

    if not infos:
        raise OSError(f"DNS resolution returned no addresses for '{host}'.")

    for info in infos:
        sockaddr = info[4]
        ip_str = sockaddr[0].split("%")[0]  # strip IPv6 scope id if any
        _check_ip_is_public(ip_str)

    return raw, host


def _safe_get(
    url: str,
    accept: str,
    max_bytes: int,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    same_host: str | None = None,
    resolver=socket.getaddrinfo,
    session: requests.Session | None = None,
) -> tuple[int, dict[str, str], bytes, str]:
    """Perform an SSRF-validated GET with manual redirect checking and bounded body read."""
    http = session or requests
    curr_url = url

    for _ in range(MAX_REDIRECTS + 1):
        curr_url, host = validate_public_http_url(curr_url, resolver=resolver)
        if same_host is not None and host != same_host:
            raise SSRFBlockedError(f"Refused cross-domain redirect to '{host}' (expected '{same_host}').")

        _polite_wait(min_interval_s)
        resp = http.get(
            curr_url,
            headers={"User-Agent": USER_AGENT, "Accept": accept},
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        try:
            if resp.status_code in {301, 302, 303, 307, 308}:
                loc = resp.headers.get("Location")
                if not loc:
                    raise OSError(f"HTTP {resp.status_code} redirect without Location header.")
                curr_url = urljoin(curr_url, loc)
                continue

            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                raise ValueError(f"Content-Length {cl} exceeds limit of {max_bytes} bytes.")

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=32768):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"Response body exceeds limit of {max_bytes} bytes.")
                chunks.append(chunk)
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status_code, headers, b"".join(chunks), curr_url
        finally:
            resp.close()

    raise OSError(f"Exceeded maximum redirects ({MAX_REDIRECTS}).")


def _load_robots_parser(
    scheme: str,
    netloc: str,
    host: str,
    timeout: float,
    min_interval_s: float,
    resolver,
    session: requests.Session | None,
) -> urllib.robotparser.RobotFileParser:
    robots_url = f"{scheme}://{netloc}/robots.txt"
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(robots_url)
    try:
        status, _, body, _ = _safe_get(
            robots_url,
            accept="text/plain,*/*;q=0.5",
            max_bytes=256 * 1024,
            timeout=timeout,
            min_interval_s=min_interval_s,
            same_host=host,
            resolver=resolver,
            session=session,
        )
    except SSRFBlockedError:
        raise
    except Exception:
        # Unreachable robots.txt: treat site as unreachable by disallowing all
        rp.disallow_all = True
        return rp

    if status in {401, 403}:
        rp.disallow_all = True
    elif 200 <= status < 300:
        rp.parse(body.decode("utf-8", errors="replace").splitlines())
    else:
        rp.allow_all = True
    return rp


def discover_authorized_url_candidates(
    page_urls: list[str],
    authorized_confirmed: bool,
    user: str = "anonymous",
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    resolver=socket.getaddrinfo,
    session: requests.Session | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Validate ownership consent, enforce SSRF + robots.txt + same-domain, extract <=30 image URLs/page."""
    clean_urls = [u.strip() for u in page_urls if u and u.strip()]
    url_digests = [hashlib.sha256(u.encode("utf-8")).hexdigest()[:16] for u in clean_urls]

    if not authorized_confirmed:
        append_event(
            user,
            "authorized_url_blocked",
            {"authorized_confirmed": False, "url_count": len(clean_urls), "url_sha256_prefixes": url_digests},
            db_path=db_path,
        )
        raise AuthorizationRequiredError(
            "Scan blocked: you must tick 'I own or am authorized to scan this site' before scanning URLs."
        )

    append_event(
        user,
        "authorized_url_authorized",
        {"authorized_confirmed": True, "url_count": len(clean_urls), "url_sha256_prefixes": url_digests},
        db_path=db_path,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    candidates: list[dict] = []
    page_statuses: list[dict] = []
    robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}

    for p_idx, page_url in enumerate(clean_urls):
        try:
            valid_url, page_host = validate_public_http_url(page_url, resolver=resolver)
        except (SSRFBlockedError, OSError) as exc:
            reason = str(exc)
            page_statuses.append({"url": page_url, "status": "inaccessible", "reason": reason})
            candidates.append({
                "rel": f"authorized_url/page_{p_idx:02d}_blocked",
                "source_category": "authorized_url",
                "source_label": AUTHORIZED_URL_LABEL,
                "simulated": False,
                "is_remote": True,
                "fetch_kind": "inaccessible_precheck",
                "fetch_url": page_url,
                "ref_type": "url",
                "source_ref": page_url,
                "collected_at": now_iso,
                "precheck_reason": reason,
            })
            continue

        parsed = urlparse(valid_url)
        origin_key = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        try:
            if origin_key not in robots_cache:
                robots_cache[origin_key] = _load_robots_parser(
                    parsed.scheme.lower(),
                    parsed.netloc,
                    page_host,
                    timeout,
                    min_interval_s,
                    resolver,
                    session,
                )
            rp = robots_cache[origin_key]
        except SSRFBlockedError as exc:
            page_statuses.append({"url": page_url, "status": "inaccessible", "reason": str(exc)})
            continue

        if not rp.can_fetch(USER_AGENT, valid_url):
            reason = "Blocked by site robots.txt (or site unreachable)."
            page_statuses.append({"url": valid_url, "status": "inaccessible", "reason": reason})
            candidates.append({
                "rel": f"authorized_url/page_{p_idx:02d}_robots",
                "source_category": "authorized_url",
                "source_label": AUTHORIZED_URL_LABEL,
                "simulated": False,
                "is_remote": True,
                "fetch_kind": "inaccessible_precheck",
                "fetch_url": valid_url,
                "ref_type": "url",
                "source_ref": valid_url,
                "collected_at": now_iso,
                "precheck_reason": reason,
            })
            continue

        try:
            status, headers, body, final_url = _safe_get(
                valid_url,
                accept="text/html,application/xhtml+xml,image/*;q=0.9",
                max_bytes=MAX_IMAGE_BYTES,
                timeout=timeout,
                min_interval_s=min_interval_s,
                same_host=page_host,
                resolver=resolver,
                session=session,
            )
        except (SSRFBlockedError, requests.RequestException, OSError, ValueError) as exc:
            reason = f"{exc.__class__.__name__}: {exc}"
            page_statuses.append({"url": valid_url, "status": "inaccessible", "reason": reason})
            candidates.append({
                "rel": f"authorized_url/page_{p_idx:02d}_unreachable",
                "source_category": "authorized_url",
                "source_label": AUTHORIZED_URL_LABEL,
                "simulated": False,
                "is_remote": True,
                "fetch_kind": "inaccessible_precheck",
                "fetch_url": valid_url,
                "ref_type": "url",
                "source_ref": valid_url,
                "collected_at": now_iso,
                "precheck_reason": reason,
            })
            continue

        if status >= 400:
            reason = f"HTTP {status}"
            page_statuses.append({"url": valid_url, "status": "inaccessible", "reason": reason})
            candidates.append({
                "rel": f"authorized_url/page_{p_idx:02d}_http_{status}",
                "source_category": "authorized_url",
                "source_label": AUTHORIZED_URL_LABEL,
                "simulated": False,
                "is_remote": True,
                "fetch_kind": "inaccessible_precheck",
                "fetch_url": valid_url,
                "ref_type": "url",
                "source_ref": valid_url,
                "collected_at": now_iso,
                "precheck_reason": reason,
            })
            continue

        ctype = (headers.get("content-type") or "").lower()
        img_urls: list[str] = []
        if ctype.startswith("image/"):
            img_urls = [final_url]
        else:
            parser = _ImgExtractor()
            parser.feed(body[:MAX_HTML_BYTES].decode("utf-8", errors="replace"))
            seen_u: set[str] = set()
            for raw_src in parser.srcs:
                resolved = urljoin(final_url, raw_src)
                p_img = urlparse(resolved)
                if p_img.scheme.lower() not in {"http", "https"}:
                    continue
                if (p_img.hostname or "").lower().rstrip(".") != page_host:
                    continue  # same-domain images only
                if resolved in seen_u:
                    continue
                if not rp.can_fetch(USER_AGENT, resolved):
                    continue
                seen_u.add(resolved)
                img_urls.append(resolved)
                if len(img_urls) >= MAX_IMAGES_PER_PAGE:
                    break

        page_statuses.append({"url": valid_url, "status": "ok", "images_discovered": len(img_urls), "reason": ""})
        for i_idx, img_u in enumerate(img_urls[:MAX_IMAGES_PER_PAGE]):
            short_h = hashlib.sha256(img_u.encode("utf-8")).hexdigest()[:12]
            candidates.append({
                "rel": f"authorized_url/{page_host}_{p_idx:02d}_{i_idx:02d}_{short_h}",
                "source_category": "authorized_url",
                "source_label": AUTHORIZED_URL_LABEL,
                "simulated": False,
                "is_remote": True,
                "fetch_kind": "authorized_url",
                "fetch_url": img_u,
                "allowed_host": page_host,
                "ref_type": "url",
                "source_ref": img_u,
                "page_url": valid_url,
                "collected_at": now_iso,
            })

    overall = "ok" if any(p["status"] == "ok" for p in page_statuses) else "inaccessible"
    return {
        "status": overall,
        "label": AUTHORIZED_URL_LABEL,
        "pages": page_statuses,
        "candidates": candidates,
    }


def fetch_authorized_image_in_memory(
    fetch_url: str,
    allowed_host: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    preview_px: int = 96,
    resolver=socket.getaddrinfo,
    session: requests.Session | None = None,
) -> dict:
    """SSRF-guarded in-memory fetch + decompression-bomb check + SHA-256/pHash. Keeps no originals."""
    try:
        _, host = validate_public_http_url(fetch_url, resolver=resolver)
        target_host = allowed_host or host
        status, headers, raw_bytes, _ = _safe_get(
            fetch_url,
            accept="image/*",
            max_bytes=MAX_IMAGE_BYTES,
            timeout=timeout,
            min_interval_s=min_interval_s,
            same_host=target_host,
            resolver=resolver,
            session=session,
        )
    except (SSRFBlockedError, requests.RequestException, OSError, ValueError) as exc:
        return {"ok": False, "reason": f"{exc.__class__.__name__}: {exc}"}

    if status >= 400:
        return {"ok": False, "reason": f"HTTP {status}"}

    ctype = (headers.get("content-type") or "").lower()
    if not ctype.startswith("image/"):
        return {"ok": False, "reason": f"Rejected non-image Content-Type '{ctype or 'missing'}'"}

    if not raw_bytes:
        return {"ok": False, "reason": "Empty image body"}

    old_max_px = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = min(old_max_px or MAX_IMAGE_PIXELS, MAX_IMAGE_PIXELS)
    try:
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            w, h = probe.size
            if w * h > MAX_IMAGE_PIXELS:
                return {"ok": False, "reason": f"Decompression bomb guard triggered ({w}x{h} px)"}
            rgb = probe.convert("RGB")
            phash64 = str(imagehash.phash(rgb, hash_size=8))
            thumb = rgb.copy()
            thumb.thumbnail((preview_px, preview_px))
            tbuf = io.BytesIO()
            thumb.save(tbuf, format="JPEG", quality=75)
            thumb_b64 = base64.b64encode(tbuf.getvalue()).decode("ascii")
    except (Image.DecompressionBombError, OSError, ValueError) as exc:
        return {"ok": False, "reason": f"Image decode rejected: {exc}"}
    finally:
        Image.MAX_IMAGE_PIXELS = old_max_px
        del raw_bytes

    return {
        "ok": True,
        "reason": "",
        "sha256": sha256,
        "phash64": phash64,
        "thumbnail_b64_jpeg": thumb_b64,
    }
