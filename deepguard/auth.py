"""User authentication and per-user session helpers."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from deepguard.audit import append_event
from deepguard.db import get_connection, init_db

_PBKDF2_ITERATIONS = 120_000


def _hash_password(password: str, salt: str) -> str:
    """Derive a hex-encoded PBKDF2-HMAC-SHA256 digest."""
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    )
    return dk.hex()


def register_user(
    username: str,
    password: str,
    db_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Register a new user with salted PBKDF2 password hashing."""
    clean_user = username.strip()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    init_db(db_path)
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?;", (clean_user,)
        ).fetchone()
        if existing is not None:
            return False, "Username already exists."
        conn.execute(
            """
            INSERT INTO users (username, password_hash, salt, created_at)
            VALUES (?, ?, ?, ?);
            """,
            (clean_user, pw_hash, salt, created_at),
        )
        new_id = conn.execute(
            "SELECT id FROM users WHERE username = ?;", (clean_user,)
        ).fetchone()["id"]
    append_event(clean_user, "register", {"user_id": new_id}, db_path=db_path)
    return True, "Account created. You can now sign in."


def authenticate_user(
    username: str,
    password: str,
    db_path: Path | str | None = None,
) -> dict | None:
    """Verify credentials and return user dict if valid, else None."""
    init_db(db_path)
    clean_user = username.strip()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, salt, created_at FROM users WHERE username = ?;",
            (clean_user,),
        ).fetchone()
    if row is None:
        append_event(clean_user, "login_failed", {"reason": "unknown_user"}, db_path=db_path)
        return None

    candidate_hash = _hash_password(password, row["salt"])
    if not hmac.compare_digest(candidate_hash, row["password_hash"]):
        append_event(clean_user, "login_failed", {"user_id": row["id"], "reason": "bad_password"}, db_path=db_path)
        return None

    append_event(row["username"], "login", {"user_id": row["id"]}, db_path=db_path)

    return {
        "id": row["id"],
        "username": row["username"],
        "created_at": row["created_at"],
    }


def get_current_user() -> dict | None:
    """Return the currently logged-in user from Streamlit session state."""
    return st.session_state.get("auth_user")


def logout_user() -> None:
    """Clear the authenticated user from session state."""
    st.session_state.pop("auth_user", None)


def _password_strength_html(pw: str) -> str:
    """Compute a 4-criterion password strength meter (length, mixed case, digit, symbol)."""
    has_len = len(pw) >= 6
    has_long = len(pw) >= 10
    has_mixed = any(c.islower() for c in pw) and any(c.isupper() for c in pw)
    has_digit = any(c.isdigit() for c in pw)
    has_sym = any(not c.isalnum() for c in pw)

    base = score_base(has_len, has_mixed, has_digit, has_sym)
    score = base + (1 if has_long and base >= 3 else 0)
    pct = min(100, int((score / 5.0) * 100)) if pw else 0
    if score <= 1:
        label, color = ("Short" if pw and not has_len else "Weak"), "#6D0808"
    elif score == 2:
        label, color = "Fair", "#B5852A"
    elif score == 3:
        label, color = "Good", "#757D6F"
    else:
        label, color = "Strong", "#3F5E36"

    checks = [("6+", has_len), ("Aa", has_mixed), ("0-9", has_digit), ("#!", has_sym)]
    pills = " · ".join(f"{'✓' if ok else '○'} {name}" for name, ok in checks)
    return (
        f'<div class="dg-pw-wrap">'
        f'<div class="dg-pw-track"><div class="dg-pw-fill" style="width:{pct}%;background:{color};"></div></div>'
        f'<div class="dg-pw-meta"><span>{label}</span><span>{pills}</span></div>'
        f"</div>"
    )


def score_base(a: bool, b: bool, c: bool, d: bool) -> int:
    return int(a) + int(b) + int(c) + int(d)


def _registration_checkmark_html(msg: str) -> str:
    return (
        '<div class="dg-reg-ok">'
        '<svg width="24" height="24" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="14" cy="14" r="13" fill="#2D0000" stroke="#757D6F" stroke-width="1.5"/>'
        '<path class="dg-check-path" d="M8 14.5L12.2 18.5L20 10" stroke="#EEEAD7" '
        'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
        f"<span>{msg}</span>"
        "</div>"
    )


def render_auth_gate(db_path: Path | str | None = None) -> dict | None:
    """Render centered glass sign-in card (logo, tagline, form, Sign in / Register switch)."""
    from deepguard.theme import shield_svg

    user = get_current_user()
    if user is not None:
        with st.sidebar:
            st.markdown(
                f'<div style="border-top:1px solid rgba(238,234,215,0.2);padding-top:0.65rem;'
                f'margin-top:0.75rem;font-size:0.92rem;color:#EEEAD7;">'
                f"User: <strong>{user['username']}</strong></div>",
                unsafe_allow_html=True,
            )
            if st.button("Sign out", key="deepguard_sign_out"):
                logout_user()
                st.rerun()
        return user

    _, center, _ = st.columns([1, 1.45, 1])
    with center:
        with st.container(border=True):
            st.markdown(
                f'<div class="dg-auth-head">'
                f'<div class="dg-auth-logo">{shield_svg(52, cream_stroke=True)}</div>'
                f'<div class="dg-auth-tagline">Protect your face. Prove the fake.</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
            login_tab, register_tab = st.tabs(["Sign in", "Register"])

            with login_tab:
                with st.form("login_form"):
                    username = st.text_input("Username", placeholder="Username")
                    password = st.text_input("Password", type="password", placeholder="Password")
                    submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
                if submitted:
                    if not username.strip() or not password:
                        st.error("Enter username and password.")
                    else:
                        authed = authenticate_user(username, password, db_path=db_path)
                        if authed is None:
                            st.error("Invalid username or password.")
                        else:
                            st.session_state["auth_user"] = authed
                            st.rerun()

            with register_tab:
                new_user = st.text_input("Username", placeholder="Min 3 characters", key="dg_reg_user")
                new_pw = st.text_input("Password", type="password", placeholder="Min 6 characters", key="dg_reg_pw")
                st.markdown(_password_strength_html(new_pw), unsafe_allow_html=True)
                confirm_pw = st.text_input("Confirm password", type="password", placeholder="Repeat password", key="dg_reg_pw2")
                reg_consent = st.checkbox(
                    "Educational prototype: local vault, probabilistic results.",
                    value=False,
                    key="dg_reg_consent",
                )

                if st.button("Create account", type="primary", key="dg_reg_submit", use_container_width=True):
                    if len(new_user.strip()) < 3:
                        st.error("Username must be at least 3 characters.")
                    elif len(new_pw) < 6:
                        st.error("Password must be at least 6 characters.")
                    elif new_pw != confirm_pw:
                        st.error("Passwords do not match.")
                    elif not reg_consent:
                        st.error("Tick consent first.")
                    else:
                        ok, msg = register_user(new_user, new_pw, db_path=db_path)
                        if ok:
                            st.markdown(_registration_checkmark_html(msg), unsafe_allow_html=True)
                        else:
                            st.error(msg)

    return None
