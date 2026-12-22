"""Shared Streamlit UI helpers and runtime capability detection."""

from __future__ import annotations

import importlib.util
import shutil

import streamlit as st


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
