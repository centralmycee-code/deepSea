"""Fast tests for deepfake detector preprocessing, GPU status, honest fallbacks, and no-GPU bench safety."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image

import benchmarks.bench_cuda as bench_cuda
import deepguard.detector_cuda as det
from deepguard.detector_cuda import (
    CPU_FALLBACK_BANNER,
    classify_likelihood,
    detect_images,
    has_cuda_gpu,
    preprocess_batch_cpu,
)


def _png_bytes(size: tuple[int, int] = (96, 64), color: tuple[int, int, int] = (255, 0, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _bmp_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="BMP")
    return buf.getvalue()


def test_preprocess_batch_cpu_shape_and_normalization() -> None:
    a = np.zeros((40, 80, 3), dtype=np.uint8)
    b = np.full((120, 90, 3), 255, dtype=np.uint8)
    out = preprocess_batch_cpu([a, b], out_size=(224, 224), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    assert out.shape == (2, 3, 224, 224) and out.dtype == np.float32
    assert np.allclose(out[0], -1.0, atol=1e-5)
    assert np.allclose(out[1], 1.0, atol=1e-5)


def test_gpu_status_follows_torch_cuda_and_surfaces_kernel_error(monkeypatch) -> None:
    """GPU status == torch.cuda.is_available(); kernel failure labels preproc CPU and shows real exception."""
    fake_torch_cuda = types.SimpleNamespace(is_available=lambda: True)
    fake_torch = types.SimpleNamespace(cuda=fake_torch_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert has_cuda_gpu() is True

    fake_torch_cuda.is_available = lambda: False
    assert has_cuda_gpu() is False

    # Now simulate GPU inference available, HF available, but CuPy RawKernel raises an exception
    monkeypatch.setattr(det, "has_cuda_gpu", lambda: True)
    monkeypatch.setattr(det, "has_torch_transformers", lambda: True)

    def _boom_cuda(_rgbs):
        raise RuntimeError("NVRTC compile failed: missing nvrtc.so")

    monkeypatch.setattr(det, "preprocess_batch_cuda", _boom_cuda)
    monkeypatch.setattr(det, "infer_batch_torch", lambda batch, device_str="cuda", model_id=det.HF_MODEL_ID: (np.array([72.5], dtype=np.float32), 12.0))

    out = detect_images([{"id": "sample.png", "bytes": _png_bytes()}], threshold=50.0)
    assert out["is_cuda"] is True
    assert out["inference_device"] == "cuda"
    assert out["preprocess_device"] == "cpu"
    assert "NVRTC compile failed: missing nvrtc.so" in (out["banner"] or "")
    assert "CPU" in (out["banner"] or "")
    assert out["results"][0]["preprocess_device"] == "cpu"
    assert out["results"][0]["inference_device"] == "cuda"
    assert out["results"][0]["likelihood_pct"] == 72.5


def test_detect_images_no_silent_ela_and_error_handling() -> None:
    assert classify_likelihood(80.0, threshold=50.0, uncertain_band=10.0) == "likely manipulated"
    assert classify_likelihood(50.0, threshold=50.0, uncertain_band=10.0) == "uncertain"
    assert classify_likelihood(15.0, threshold=50.0, uncertain_band=10.0) == "likely genuine"

    out = detect_images(
        [
            {"id": "good.png", "bytes": _png_bytes()},
            {"id": "bad_corrupt.jpg", "bytes": b"not-an-image"},
            {"id": "unsupported.bmp", "bytes": _bmp_bytes()},
        ],
        threshold=50.0,
        force_cpu=True,
    )
    assert out["device"] == "cpu" and not out["is_cuda"]
    assert CPU_FALLBACK_BANNER in (out["banner"] or "")
    r_good, r_bad, r_bmp = out["results"]
    if det.has_torch_transformers():
        assert r_good["status"] == "ok" and 0.0 <= r_good["likelihood_pct"] <= 100.0
    else:
        # Must NOT silently substitute an ELA heuristic score
        assert r_good["status"] == "error"
        assert r_good["likelihood_pct"] is None
        assert r_good["label"] == "unavailable"
    assert r_bad["status"] == "error" and r_bad["label"] == "unsupported/unreadable"
    assert r_bmp["status"] == "error" and "BMP" in (r_bmp["error"] or "")


def test_bench_cuda_refuses_without_gpu(monkeypatch, tmp_path: Path) -> None:
    if has_cuda_gpu():
        return
    monkeypatch.setattr(bench_cuda, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(bench_cuda, "CSV_OUT", tmp_path / "cuda_bench.csv")
    monkeypatch.setattr(bench_cuda, "EVIDENCE_OUT", tmp_path / "gpu_evidence.txt")
    rc = bench_cuda.main(["--trials", "3"])
    assert rc == 1
    assert not (tmp_path / "cuda_bench.csv").exists()
    assert not (tmp_path / "gpu_evidence.txt").exists()
