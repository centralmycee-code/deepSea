"""DeepGuard Home Page: two-column sign-in hero, plain-language guide, and SVG pipeline diagram."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import (
    explainer,
    hero,
    inject_theme,
    pipeline_diagram_svg,
    status_badge,
    step_card,
)
from deepguard.ui import is_demo_mode, render_environment_banners


def _render_how_it_works() -> None:
    with st.expander("How DeepGuard Works — 4-Stage Protection Pipeline", expanded=False):
        st.markdown(pipeline_diagram_svg(), unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                "**1. Lock Your Original**\n\n"
                "Your photo is encrypted with Fernet AES and given an exact seal (`SHA-256`) "
                "plus a visual look-alike code (`pHash`)."
            )
        with c2:
            st.markdown(
                "**2. Search in Parallel**\n\n"
                "Worker processes split candidate files and public URLs across MPI ranks and "
                "flag images that look at least 60% visually similar."
            )
        with c3:
            st.markdown(
                "**3. Check for Manipulation**\n\n"
                "Qualifying matches are resized on GPU (or labeled CPU preview) and scored "
                "0–100% by a pretrained Vision Transformer."
            )
        with c4:
            st.markdown(
                "**4. Package Proof**\n\n"
                "Camera/editor metadata and file seals are bundled into a verifiable ZIP "
                "archive for user-reviewed simulated NCCIA reporting."
            )


def main() -> None:
    st.set_page_config(
        page_title="DeepGuard — Protect Your Face. Prove the Fake.",
        page_icon="🛡️",
        layout="wide",
    )
    init_db()
    inject_theme("home")
    caps = render_environment_banners()

    demo_mode = is_demo_mode()
    with st.sidebar:
        st.caption(
            f"Mode: **{'SIMULATED default' if demo_mode else 'Live'}** · "
            f"Compute: **{'CUDA GPU' if caps['cuda'] else 'CPU preview'}**"
        )

    user = render_auth_gate()
    if user is None:
        st.write("")
        _render_how_it_works()
        return

    hero(
        f"Welcome back, {user['username']}",
        "Protect your face. Prove the fake. Follow the four guided stages below from private encryption to forensic packaging.",
        badge_text="DEEPGUARD OVERVIEW",
    )
    explainer(
        "What this page does",
        "Gives you a plain-language overview of the four-step DeepGuard workflow and your current runtime "
        "capabilities. Start in the Vault to upload a reference image, or jump straight to Scan to run the "
        "deterministic simulated demo cases.",
        next_page="pages/1_Vault.py",
        next_label="Next step: 1 · Vault →",
    )

    col_a, col_b = st.columns(2)
    with col_a:
        step_card(
            1,
            "Image Vault — Lock Reference Photos",
            "Encrypt your reference images per account so nobody else can read them, and compute exact + visual fingerprints.",
            badge_html=status_badge("Fernet Encrypted", "ok"),
        )
        if st.button("Open 1 · Image Vault", key="home_go_vault"):
            st.switch_page("pages/1_Vault.py")

        step_card(
            3,
            "Scan & Detect — Find Matches & Score Manipulation",
            "Search simulated collections (and optional public or authorized live sources) and run the deepfake classifier on matches.",
            badge_html=status_badge("SIMULATED + LIVE", "simulated"),
        )
        if st.button("Open 3 · Scan & Detect", key="home_go_scan", type="primary"):
            st.switch_page("pages/3_Scan.py")

    with col_b:
        step_card(
            2,
            "Audit Chain — Verify Tamper-Evident History",
            "Inspect the cryptographic activity ledger (only IDs and seals, never photos or filenames) and test the safe tamper demo.",
            badge_html=status_badge("SHA-256 Chained", "ok"),
        )
        if st.button("Open 2 · Audit Chain", key="home_go_audit"):
            st.switch_page("pages/2_Audit.py")

        step_card(
            4,
            "Results & Report — Inspect Metadata & Build Evidence ZIP",
            "Read plain-English summaries for every match, check camera/editor metadata, download a signed ZIP, and preview NCCIA reporting.",
            badge_html=status_badge("SIMULATED Report", "warning"),
        )
        if st.button("Open 4 · Results & NCCIA Report", key="home_go_results"):
            st.switch_page("pages/4_Results_Report.py")

    st.write("")
    _render_how_it_works()


if __name__ == "__main__":
    main()
