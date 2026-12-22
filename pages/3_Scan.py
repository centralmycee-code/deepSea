"""Page 3: Scan (seed SIMULATED demo data; MPI search added in step 3)."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — Scan", page_icon="🔎", layout="wide")


def render_seed_section() -> None:
    st.subheader("Demo data (SIMULATED)")
    st.caption("All corpora are SIMULATED: synthetic Pillow images, no real people, no real URLs.")
    if st.button("Seed demo data"):
        from deepguard.seeder import seed_demo

        rows = seed_demo()
        st.success(f"Seeded {len(rows)} SIMULATED files (deterministic; reseeding gives identical files).")
        st.dataframe(rows, width="stretch", hide_index=True)


def main() -> None:
    init_db()
    render_environment_banners()
    st.header("Scan SIMULATED sources")
    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to scan.")
        return
    render_seed_section()


if __name__ == "__main__":
    main()
