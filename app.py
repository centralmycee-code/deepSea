"""DeepGuard Streamlit entry point and environment capability banner."""

from __future__ import annotations

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.ui import is_demo_mode, render_environment_banners


def main() -> None:
    st.set_page_config(
        page_title="DeepGuard — Educational PDC Digital Image Vault",
        page_icon="🛡️",
        layout="wide",
    )
    init_db()
    caps = render_environment_banners()

    st.title("DeepGuard")
    st.caption(
        "Educational PDC (Parallel and Distributed Computing) project: encrypted digital image "
        "vault, distributed MPI search, CUDA deepfake assessment, metadata forensics, and "
        "user-reviewed NCCIA (Pakistan) evidence packaging."
    )

    demo_mode = is_demo_mode()
    with st.sidebar:
        st.header("Environment")
        st.write(f"Mode: **{'Demo (Simulated)' if demo_mode else 'Live'}**")
        st.write(f"CUDA GPU: **{'Available' if caps['cuda'] else 'CPU Preview Only'}**")
        st.write(f"MPI (`mpirun`): **{'Available' if caps['mpi'] else 'Unavailable'}**")

    user = render_auth_gate()
    if user is not None:
        st.success(
            f"Welcome, **{user['username']}**. Use the sidebar to open **1_Vault** "
            "and upload or manage your encrypted private images."
        )


if __name__ == "__main__":
    main()
