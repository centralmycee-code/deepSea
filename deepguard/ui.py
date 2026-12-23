"""Shared Streamlit UI helpers, runtime capability detection, and compact top status strip."""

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


def render_environment_banners(mpi_ranks: int = 1, show_alerts: bool = True) -> dict[str, bool]:
    """Render the compact top status badge strip + concise spec-required notices."""
    caps = detect_runtime_capabilities()
    demo = is_demo_mode()

    data_badge = status_badge("SIMULATED data (default)", "simulated") if demo else status_badge("LIVE mode", "live")
    gpu_badge = (
        status_badge("CUDA GPU active", "ok")
        if caps["cuda"]
        else status_badge("CPU preview", "warning")
    )
    mpi_label = f"MPI: {mpi_ranks} ranks" if caps["mpi"] else "MPI: 1 rank (single-process)"
    mpi_badge = status_badge(mpi_label, "ok" if caps["mpi"] else "neutral")
    proto_badge = status_badge("Probabilistic prototype", "neutral")

    st.markdown(
        f'<div class="dg-status-strip">'
        f'<span class="dg-strip-title">System Status</span>'
        f"{data_badge}{gpu_badge}{mpi_badge}{proto_badge}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if show_alerts:
        if not caps["cuda"]:
            c1, c2 = st.columns([1, 1.35])
            with c1:
                st.info("Educational prototype, probabilistic results", icon="ℹ️")
            with c2:
                st.warning(
                    "CPU fallback: does not satisfy the CUDA requirement (run Colab T4 notebook for GPU).",
                    icon="⚠️",
                )
        else:
            st.info("Educational prototype, probabilistic results", icon="ℹ️")

    return caps
