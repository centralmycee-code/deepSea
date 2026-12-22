"""Allowlist-locked self-hosted Onion Lab fetcher via socks5h://127.0.0.1:9050.

Hard security & ethical boundaries:
- Fetches ONLY hosts explicitly listed in the self-hosted allowlist file
  (``onion_lab/runtime/allowlist.txt``).
- Hard-refuses ANY unlisted ``.onion`` or clearnet host, logs a warning, and writes a
  ``tor_allowlist_refused`` audit event. Never crawls third-party onion sites.
- Routes ``.onion`` traffic exclusively through ``socks5h://127.0.0.1:9050`` (remote
  hostname resolution over SOCKS5h — supports ``requests``+``PySocks`` as well as a
  built-in RFC-1928 SOCKS5h socket transport so zero extra C libraries are required).
- Enforces timeouts, bounded retries, polite rate limiting, and zero raw persistence
  (images are fingerprinted in RAM only and immediately discarded).
- Label: ``"SIMULATED Tor resource (self-hosted)"``.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import logging
import socket
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import imagehash
import requests
from PIL import Image

from deepguard.audit import append_event
from onion_lab.start_lab import (
    ALLOWLIST_FILE,
    RUNTIME_STATE_FILE,
    TOR_FALLBACK_BANNER,
    TOR_SOCKS_HOST,
    TOR_SOCKS_PORT,
    TOR_SOURCE_LABEL,
)

logger = logging.getLogger("deepguard.tor_source")

SOCKS5H_PROXY_URL = f"socks5h://{TOR_SOCKS_HOST}:{TOR_SOCKS_PORT}"
MAX_ONION_BYTES = 5 * 1024 * 1024
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_RETRIES = 2
MIN_REQUEST_INTERVAL_S = 0.15

_LAST_REQ_TS = 0.0


class AllowlistRefusedError(PermissionError):
    """Raised when a requested host is not in the self-hosted Onion Lab allowlist."""


def _polite_wait(min_interval_s: float = MIN_REQUEST_INTERVAL_S) -> None:
    global _LAST_REQ_TS
    if min_interval_s <= 0:
        return
    elapsed = time.monotonic() - _LAST_REQ_TS
    if elapsed < min_interval_s:
        time.sleep(min_interval_s - elapsed)
    _LAST_REQ_TS = time.monotonic()


def load_allowlist(allowlist_path: Path | str | None = None) -> set[str]:
    """Load normalized host / host:port entries from the runtime allowlist file."""
    path = Path(allowlist_path) if allowlist_path else ALLOWLIST_FILE
    if not path.exists():
        return set()
    allowed: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip().lower()
        if entry and not entry.startswith("#"):
            allowed.add(entry)
    return allowed


def _log_and_refuse(target: str, reason: str, is_onion: bool, db_path: Path | str | None) -> None:
    target_hash = hashlib.sha256(target.encode("utf-8")).hexdigest()[:16]
    logger.warning("Tor crawler hard-refused '%s' (%s, sha256=%s)", target, reason, target_hash)
    try:
        append_event(
            "tor_crawler",
            "tor_allowlist_refused",
            {"authority_sha256_prefix": target_hash, "is_onion": is_onion, "reason": reason},
            db_path=db_path,
        )
    except Exception:
        pass
    raise AllowlistRefusedError(f"Hard-refused '{target}': {reason}.")


def verify_host_allowlisted(
    url: str,
    allowlist_path: Path | str | None = None,
    db_path: Path | str | None = None,
) -> tuple[str, str, int, bool]:
    """Enforce allowlist membership. Returns ``(clean_url, host, port, is_onion)`` or raises."""
    parsed = urlparse((url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    is_onion = host.endswith(".onion")

    if scheme != "http":
        _log_and_refuse(
            f"{scheme}://{host or 'unknown'}",
            f"scheme '{scheme or 'empty'}' not permitted (http only)",
            is_onion,
            db_path,
        )

    port = parsed.port or 80
    if not host:
        _log_and_refuse(url or "", "missing_hostname", False, db_path)

    allowed = load_allowlist(allowlist_path)
    authority = f"{host}:{port}"

    # .onion matches by hostname (port 80); local fallback matches exact 127.0.0.1:<port>
    permitted = (is_onion and port == 80 and host in allowed) or (authority in allowed)
    if not permitted:
        _log_and_refuse(authority, "not_in_allowlist", is_onion, db_path)

    return url.strip(), host, port, is_onion


def _socks5h_connect(target_host: str, target_port: int, socks_host: str, socks_port: int, timeout: float) -> socket.socket:
    """Connect to (target_host, target_port) via RFC-1928 SOCKS5 with remote DNS (ATYP=0x03, socks5h)."""
    sock = socket.create_connection((socks_host, socks_port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        # Greeting: VER=5, NMETHODS=1, METHOD=0 (no auth)
        sock.sendall(b"\x05\x01\x00")
        greet = sock.recv(2)
        if len(greet) != 2 or greet[0] != 0x05 or greet[1] != 0x00:
            raise OSError("SOCKS5 handshake rejected by proxy.")

        host_bytes = target_host.encode("idna")
        if len(host_bytes) > 255:
            raise ValueError("Target hostname too long for SOCKS5h.")
        req = b"\x05\x01\x00\x03" + bytes([len(host_bytes)]) + host_bytes + struct.pack("!H", target_port)
        sock.sendall(req)

        hdr = sock.recv(4)
        if len(hdr) < 4 or hdr[0] != 0x05 or hdr[1] != 0x00:
            code = hdr[1] if len(hdr) >= 2 else -1
            raise OSError(f"SOCKS5h connect to {target_host}:{target_port} failed (reply code {code}).")

        atyp = hdr[3]
        if atyp == 0x01:
            sock.recv(4 + 2)
        elif atyp == 0x03:
            alen = sock.recv(1)[0]
            sock.recv(alen + 2)
        elif atyp == 0x04:
            sock.recv(16 + 2)
        return sock
    except Exception:
        sock.close()
        raise


def _http_get_via_socks5h(
    url: str,
    socks_host: str = TOR_SOCKS_HOST,
    socks_port: int = TOR_SOCKS_PORT,
    timeout: float = DEFAULT_TIMEOUT_S,
    max_bytes: int = MAX_ONION_BYTES,
) -> tuple[int, dict[str, str], bytes]:
    """Fetch an http://.onion URL over socks5h://127.0.0.1:9050 (PySocks or built-in RFC-1928)."""
    try:
        import socks as _pysocks  # noqa: F401  # type: ignore[import-not-found]

        has_pysocks = True
    except Exception:
        has_pysocks = False

    if has_pysocks:
        resp = requests.get(
            url,
            proxies={"http": f"socks5h://{socks_host}:{socks_port}", "https": f"socks5h://{socks_host}:{socks_port}"},
            headers={"User-Agent": "DeepGuard-OnionLab/1.0"},
            timeout=timeout,
            allow_redirects=False,
            stream=True,
        )
        try:
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=32768):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Onion response exceeds 5 MB limit.")
                chunks.append(chunk)
            return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, b"".join(chunks)
        finally:
            resp.close()

    # Pure-Python stdlib SOCKS5h transport when PySocks is not installed
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    port = parsed.port or 80
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    raw_sock = _socks5h_connect(host, port, socks_host, socks_port, timeout)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.sock = raw_sock
    try:
        conn.request("GET", path, headers={"Host": host, "User-Agent": "DeepGuard-OnionLab/1.0", "Connection": "close"})
        resp_hc = conn.getresponse()
        body = resp_hc.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError("Onion response exceeds 5 MB limit.")
        headers = {k.lower(): v for k, v in resp_hc.getheaders()}
        return resp_hc.status, headers, body
    finally:
        conn.close()


def _fetch_allowlisted_url(
    url: str,
    allowlist_path: Path | str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    db_path: Path | str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    clean_url, host, port, is_onion = verify_host_allowlisted(url, allowlist_path=allowlist_path, db_path=db_path)
    last_exc: Exception | None = None

    for attempt in range(max(1, retries + 1)):
        _polite_wait(min_interval_s)
        try:
            if is_onion:
                return _http_get_via_socks5h(clean_url, timeout=timeout)
            # Local simulation fallback bound strictly to allowlisted 127.0.0.1:<port>
            if host != "127.0.0.1":
                raise AllowlistRefusedError(f"Local simulation fallback permits 127.0.0.1 only, got '{host}'.")
            resp = requests.get(
                clean_url,
                headers={"User-Agent": "DeepGuard-OnionLab-LocalSim/1.0"},
                timeout=min(timeout, 5.0),
                allow_redirects=False,
            )
            try:
                if len(resp.content) > MAX_ONION_BYTES:
                    raise ValueError("Response exceeds 5 MB limit.")
                return resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, resp.content
            finally:
                resp.close()
        except AllowlistRefusedError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.25 * (attempt + 1))

    raise OSError(f"Unreachable after {retries + 1} attempt(s): {last_exc}")


def discover_onion_lab_candidates(
    runtime_state_path: Path | str | None = None,
    allowlist_path: Path | str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = 1,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
) -> dict:
    """Discover synthetic image URLs from the 2 self-hosted Onion Lab services."""
    state_file = Path(runtime_state_path) if runtime_state_path else RUNTIME_STATE_FILE
    allow_file = Path(allowlist_path) if allowlist_path else ALLOWLIST_FILE

    if not state_file.exists():
        return {
            "status": "inaccessible",
            "label": TOR_SOURCE_LABEL,
            "banner": TOR_FALLBACK_BANNER,
            "reason": "Self-hosted Onion Lab is not started yet.",
            "services": [],
            "candidates": [],
        }

    state = json.loads(state_file.read_text(encoding="utf-8"))
    banner = state.get("banner")
    now_iso = datetime.now(timezone.utc).isoformat()
    svc_reports: list[dict] = []
    candidates: list[dict] = []

    for svc_name, svc in (state.get("services") or {}).items():
        base_url = svc["active_base_url"].rstrip("/")
        local_url = svc["local_url"].rstrip("/")
        onion_host = svc.get("onion_hostname")
        index_url = f"{base_url}/index.json"

        used_fallback = False
        try:
            st_code, _, body = _fetch_allowlisted_url(
                index_url, allowlist_path=allow_file, timeout=timeout, retries=retries, min_interval_s=min_interval_s
            )
            if st_code != 200:
                raise OSError(f"HTTP {st_code}")
            listing = json.loads(body.decode("utf-8"))
        except AllowlistRefusedError as exc:
            svc_reports.append({"service": svc_name, "onion": onion_host, "status": "inaccessible", "reason": str(exc)})
            continue
        except Exception as exc:
            # If .onion failed mid-run and local_url is allowlisted, try local fallback with banner
            if base_url != local_url and f"127.0.0.1:{urlparse(local_url).port}" in load_allowlist(allow_file):
                try:
                    st_code, _, body = _fetch_allowlisted_url(
                        f"{local_url}/index.json", allowlist_path=allow_file, timeout=4.0, retries=0
                    )
                    if st_code != 200:
                        raise OSError(f"HTTP {st_code}")
                    listing = json.loads(body.decode("utf-8"))
                    base_url = local_url
                    banner = TOR_FALLBACK_BANNER
                    used_fallback = True
                except Exception as exc2:
                    reason = f"{svc_name} unreachable ({exc2})"
                    svc_reports.append({"service": svc_name, "onion": onion_host, "status": "inaccessible", "reason": reason})
                    candidates.append({
                        "rel": f"onion_lab/{svc_name}_unreachable",
                        "source_category": "onion_lab",
                        "source_label": TOR_SOURCE_LABEL,
                        "simulated": True,
                        "is_remote": True,
                        "fetch_kind": "inaccessible_precheck",
                        "ref_type": "url",
                        "source_ref": f"{base_url}/index.json",
                        "collected_at": now_iso,
                        "precheck_reason": reason,
                    })
                    continue
            else:
                reason = f"{svc_name} unreachable ({exc})"
                svc_reports.append({"service": svc_name, "onion": onion_host, "status": "inaccessible", "reason": reason})
                candidates.append({
                    "rel": f"onion_lab/{svc_name}_unreachable",
                    "source_category": "onion_lab",
                    "source_label": TOR_SOURCE_LABEL,
                    "simulated": True,
                    "is_remote": True,
                    "fetch_kind": "inaccessible_precheck",
                    "ref_type": "url",
                    "source_ref": f"{base_url}/index.json",
                    "collected_at": now_iso,
                    "precheck_reason": reason,
                })
                continue

        imgs = listing.get("images") or []
        svc_reports.append({
            "service": svc_name,
            "onion": onion_host,
            "active_url": base_url,
            "status": "ok",
            "images": len(imgs),
            "local_fallback": used_fallback or (state.get("mode") == "local_simulation"),
            "reason": "",
        })
        for fname in imgs:
            img_url = f"{base_url}/{fname}"
            candidates.append({
                "rel": f"onion_lab/{svc_name}_{fname}",
                "source_category": "onion_lab",
                "source_label": TOR_SOURCE_LABEL,
                "simulated": True,
                "is_remote": True,
                "fetch_kind": "tor_onion",
                "fetch_url": img_url,
                "allowlist_path": str(allow_file),
                "fallback_base_url": local_url,
                "ref_type": "url",
                "source_ref": f"http://{onion_host}/{fname}" if onion_host else img_url,
                "collected_at": now_iso,
            })

    overall = "ok" if any(s["status"] == "ok" for s in svc_reports) else "inaccessible"
    return {
        "status": overall,
        "label": TOR_SOURCE_LABEL,
        "mode": state.get("mode"),
        "banner": banner,
        "services": svc_reports,
        "candidates": candidates,
    }


def fetch_onion_image_in_memory(
    fetch_url: str,
    allowlist_path: Path | str | None = None,
    fallback_base_url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    min_interval_s: float = MIN_REQUEST_INTERVAL_S,
    preview_px: int = 96,
    db_path: Path | str | None = None,
) -> dict:
    """Fetch an allowlisted self-hosted onion image in memory only; hard-refuse unlisted hosts."""
    transport_note = ""
    try:
        status, headers, raw_bytes = _fetch_allowlisted_url(
            fetch_url,
            allowlist_path=allowlist_path,
            timeout=timeout,
            retries=retries,
            min_interval_s=min_interval_s,
            db_path=db_path,
        )
    except AllowlistRefusedError:
        raise
    except Exception as exc:
        if fallback_base_url and not fetch_url.startswith(fallback_base_url):
            fname = urlparse(fetch_url).path.lstrip("/")
            alt_url = f"{fallback_base_url.rstrip('/')}/{fname}"
            try:
                status, headers, raw_bytes = _fetch_allowlisted_url(
                    alt_url, allowlist_path=allowlist_path, timeout=4.0, retries=0, db_path=db_path
                )
                transport_note = TOR_FALLBACK_BANNER
            except Exception as exc2:
                return {"ok": False, "reason": f"{exc2}"}
        else:
            return {"ok": False, "reason": f"{exc}"}

    if status >= 400:
        return {"ok": False, "reason": f"HTTP {status}"}

    ctype = (headers.get("content-type") or "").lower()
    if ctype and not ctype.startswith("image/"):
        return {"ok": False, "reason": f"Non-image Content-Type '{ctype}'"}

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
        "transport_note": transport_note,
    }
