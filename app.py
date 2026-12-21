"""DeepGuard Streamlit entry point and environment capability banner."""

from __future__ import annotations

import importlib.util
import shutil

import streamlit as st

from deepguard.auth import render_auth_gate
from deepguard.db import init_db

st.set_page_config(
    page_title="DeepGuard — Educational PDC Digital Image Vault",
    page_icon="🛡️",
    layout="wide",
)


def is_demo_mode() -> bool:
    """Return whether DEMO_MODE is enabled (defaults to True)."""
    try:
        return bool(st.secrets.get("DEMO_MODE", True))
    except Exception:
        return True


def detect_runtime_capabilities() -> dict[str, bool]:
    """Detect CUDA GPU and MPI availability without requiring heavy imports."""
    has_cuda = False
    if importlib.util.find_spec("torch") is not None:
        import torch  # type: ignore[import-not-found]

        has_cuda = bool(torch.cuda.is_available())

    has_mpi = (
        importlib.util.find_spec("mpi4py") is not None
        and shutil.which("mpirun") is not None
    )
    return {"cuda": has_cuda, "mpi": has_mpi}


def render_environment_banners() -> dict[str, bool]:
    """Display persistent educational and hardware-capability banners."""
    caps = detect_runtime_capabilities()
    st.info("Educational prototype, probabilistic results", icon="ℹ️")
    if not caps["cuda"]:
        st.warning(
            "CPU PREVIEW — CPU fallback: does not satisfy the CUDA requirement. "
            "Run notebooks/gpu_demo.ipynb on Google Colab (T4 GPU) for graded CUDA/MPI execution.",
            icon="⚠️",
        )
    return caps


def main() -> None:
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
