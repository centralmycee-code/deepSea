"""Fast security tests for SSRF/private-IP refusal (7b) and Tor allowlist enforcement (7d/7e)."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from deepguard.audit import list_records
from deepguard.sources.authorized_url import (
    AuthorizationRequiredError,
    SSRFBlockedError,
    discover_authorized_url_candidates,
    validate_public_http_url,
)


def _mock_resolver_factory(ip_str: str):
    family = socket.AF_INET6 if ":" in ip_str else socket.AF_INET

    def _resolve(host: str, port: int, type: int = 0):
        return [(family, socket.SOCK_STREAM, 6, "", (ip_str, port))]

    return _resolve


def test_ssrf_and_private_ip_refusal_and_consent_gate(tmp_path: Path) -> None:
    # 1. Forbidden schemes & literal loopback/private/link-local/metadata IPs
    for bad_url in (
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "http://localhost/img.png",
        "http://127.0.0.1:8080/secret.png",
        "http://10.0.0.5/internal.jpg",
        "http://172.16.12.1/internal.jpg",
        "http://192.168.1.10/router.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/cgnat.png",
        "http://[::1]/loopback.png",
        "http://[fe80::1]/linklocal.png",
        "http://example.onion/hidden.png",
    ):
        with pytest.raises(SSRFBlockedError):
            validate_public_http_url(bad_url)

    # 2. DNS-rebinding / domain resolving to private IP must also be refused
    for private_ip in ("127.0.0.1", "10.1.2.3", "192.168.0.5", "169.254.169.254", "::ffff:127.0.0.1"):
        with pytest.raises(SSRFBlockedError):
            validate_public_http_url(
                "https://evil-rebind.example.com/photo.png",
                resolver=_mock_resolver_factory(private_ip),
            )

    # 3. Public global IP passes validation
    url, host = validate_public_http_url(
        "https://authorized.example.com/gallery",
        resolver=_mock_resolver_factory("93.184.216.34"),
    )
    assert host == "authorized.example.com" and url.startswith("https://")

    # 4. Missing authorization checkbox blocks scan and logs audit event
    db = tmp_path / "audit.db"
    with pytest.raises(AuthorizationRequiredError):
        discover_authorized_url_candidates(
            ["https://authorized.example.com/gallery"],
            authorized_confirmed=False,
            user="alice",
            db_path=db,
        )
    events = [r["event"] for r in list_records(db)]
    assert "authorized_url_blocked" in events


def test_tor_allowlist_hard_refusal_and_audit_log(tmp_path: Path) -> None:
    from crawler.tor_source import AllowlistRefusedError, fetch_onion_image_in_memory, verify_host_allowlisted

    db = tmp_path / "tor_audit.db"
    allowlist = tmp_path / "allowlist.txt"
    permitted_onion = "selfhosted2222222222222222222222222222222222222222222222.onion"
    allowlist.write_text(f"{permitted_onion}\n127.0.0.1:18991\n", encoding="utf-8")

    # Exact allowlisted .onion and exact allowlisted local fallback port pass verification
    u1, h1, p1, is_o1 = verify_host_allowlisted(f"http://{permitted_onion}/img_00.png", allowlist, db_path=db)
    assert is_o1 and h1 == permitted_onion and p1 == 80 and u1.endswith("/img_00.png")
    _, h2, p2, is_o2 = verify_host_allowlisted("http://127.0.0.1:18991/index.json", allowlist, db_path=db)
    assert not is_o2 and h2 == "127.0.0.1" and p2 == 18991

    # Third-party .onion sites, clearnet sites, wrong ports, and https must be hard-refused and logged
    for forbidden_url in (
        "http://thirdparty3333333333333333333333333333333333333333333333.onion/leak.png",
        "http://duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion/",
        "http://example.com/image.png",
        "http://127.0.0.1:9999/other_port.png",
        f"https://{permitted_onion}/tls_not_used.png",
    ):
        with pytest.raises(AllowlistRefusedError):
            fetch_onion_image_in_memory(forbidden_url, allowlist_path=allowlist, db_path=db)

    refusal_events = [r for r in list_records(db) if r["event"] == "tor_allowlist_refused"]
    assert len(refusal_events) == 5
