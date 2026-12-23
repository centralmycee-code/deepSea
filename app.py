"""DeepGuard Home Page: minimal title, 4-step row, and compact status strip."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import hero, inject_theme, pipeline_diagram_svg
from deepguard.ui import render_environment_banners, render_status_strip


def main() -> None:
    st.set_page_config(
        page_title="DeepGuard — Protect Your Face. Prove the Fake.",
        page_icon="🛡️",
        layout="wide",
    )
    init_db()
    inject_theme("home")

    user = render_auth_gate()
    if user is None:
        render_environment_banners()
        return

    hero(
        "DeepGuard",
        "Lock private photos, find look-alike copies, check manipulation scores, and package forensic evidence.",
    )

    st.markdown(
        '<div class="dg-home-steps">'
        '<div class="dg-home-step"><div class="dg-home-step-title">1 · Vault</div>'
        '<p class="dg-home-step-desc">Encrypt reference photos per account.</p></div>'
        '<div class="dg-home-step"><div class="dg-home-step-title">2 · Audit</div>'
        '<p class="dg-home-step-desc">Verify the hash-linked action ledger.</p></div>'
        '<div class="dg-home-step"><div class="dg-home-step-title">3 · Scan</div>'
        '<p class="dg-home-step-desc">Find look-alikes and score manipulation.</p></div>'
        '<div class="dg-home-step"><div class="dg-home-step-title">4 · Results</div>'
        '<p class="dg-home-step-desc">Inspect metadata and export evidence ZIP.</p></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    render_status_strip()
    st.write("")
    with st.expander("How this works", expanded=False):
        st.markdown(pipeline_diagram_svg(), unsafe_allow_html=True)
        st.markdown(
            "Use the sidebar to move through **1_Vault**, **2_Audit**, **3_Scan**, and **4_Results_Report**."
        )
    render_environment_banners()


if __name__ == "__main__":
    main()
