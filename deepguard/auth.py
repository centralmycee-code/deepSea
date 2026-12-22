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


def render_auth_gate(db_path: Path | str | None = None) -> dict | None:
    """Render login/register tabs if unauthenticated; return active user dict."""
    user = get_current_user()
    if user is not None:
        with st.sidebar:
            st.success(f"Signed in as **{user['username']}**")
            if st.button("Sign out", key="deepguard_sign_out"):
                logout_user()
                st.rerun()
        return user

    st.subheader("Sign in to DeepGuard")
    login_tab, register_tab = st.tabs(["Sign In", "Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In")
        if submitted:
            authed = authenticate_user(username, password, db_path=db_path)
            if authed is None:
                st.error("Invalid username or password.")
            else:
                st.session_state["auth_user"] = authed
                st.rerun()

    with register_tab:
        with st.form("register_form"):
            new_user = st.text_input("New Username (min 3 chars)")
            new_pw = st.text_input("New Password (min 6 chars)", type="password")
            confirm_pw = st.text_input("Confirm Password", type="password")
            reg_submitted = st.form_submit_button("Create Account")
        if reg_submitted:
            if new_pw != confirm_pw:
                st.error("Passwords do not match.")
            else:
                ok, msg = register_user(new_user, new_pw, db_path=db_path)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    return None
