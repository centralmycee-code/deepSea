"""Shared runtime capability detection and Home-page compact status strip."""

from __future__ import annotations

import importlib.util
import shutil

import streamlit as st

from deepguard.theme import status_badge


def is_demo_mode() -> bool:
    """Return whether DEMO_MODE is enabled (defaults to True)."""
    try:
        return bool(st.secrets.get("DEMO_MODE", True))
    except Exception:
        return True


def detect_runtime_capabilities() -> dict[str, bool]:
    """Detect CUDA GPU and MPI availability without top-level heavy imports."""
    has_cuda = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            has_cuda = False

    has_mpi = (
        importlib.util.find_spec("mpi4py") is not None
        and (shutil.which("mpirun") is not None or shutil.which("mpiexec") is not None)
    )
    return {"cuda": has_cuda, "mpi": has_mpi}


def render_status_strip(mpi_ranks: int = 1) -> dict[str, bool]:
    """Render the small Home status strip: Mode, Compute (GPU or CPU), MPI (ranks)."""
    caps = detect_runtime_capabilities()
    demo = is_demo_mode()

    mode_badge = status_badge("SIMULATED", "simulated") if demo else status_badge("LIVE", "live")
    comp_badge = status_badge("GPU", "gpu") if caps["cuda"] else status_badge("CPU", "cpu")
    ranks_txt = f"{mpi_ranks} ranks" if caps["mpi"] else "1 rank"

    st.markdown(
        f'<div class="dg-status-strip">'
        f"<span><strong>Mode:</strong> {mode_badge}</span>"
        f"<span><strong>Compute:</strong> {comp_badge}</span>"
        f"<span><strong>MPI:</strong> {ranks_txt}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    return caps


def render_environment_banners() -> dict[str, bool]:
    """Keep compatibility with smoke tests inside a collapsed Limitations expander."""
    caps = detect_runtime_capabilities()
    with st.expander("Limitations", expanded=False):
        st.info("Educational prototype, probabilistic results.")
        if not caps["cuda"]:
            st.warning("CPU fallback: does not satisfy the CUDA requirement (run Colab T4 notebook for GPU).")
    return caps
