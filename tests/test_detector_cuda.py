"""Fast tests for deepfake detector preprocessing, error handling, and no-GPU benchmark safety."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

import benchmarks.bench_cuda as bench_cuda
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


def test_detect_images_labels_errors_and_never_fakes_gpu() -> None:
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
    assert out["banner"] == CPU_FALLBACK_BANNER
    r_good, r_bad, r_bmp = out["results"]
    assert r_good["status"] == "ok" and 0.0 <= r_good["likelihood_pct"] <= 100.0
    assert r_good["label"] in {"likely genuine", "uncertain", "likely manipulated"}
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
