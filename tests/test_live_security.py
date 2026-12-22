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
