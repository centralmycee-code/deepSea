"""CUDA-accelerated deepfake image assessment with CuPy RawKernel preprocessing and PyTorch HF ViT.

All heavy dependencies (``cupy``, ``torch``, ``transformers``) are lazy-imported inside
functions so the Streamlit app starts fast on a CPU-only laptop.

Pipeline architecture
---------------------
1. Image validation & decoding (PIL):
   Validates format (PNG/JPEG/WEBP) and decodes RGB ``uint8`` arrays ``(H_i, W_i, 3)``.
   Unreadable or unsupported files are reported explicitly per item without aborting
   the rest of the batch.

2. Batch preprocessing (resize to 224x224 + mean/std normalization to NCHW float32):
   * GPU path (``preprocess_batch_cuda`` — CuPy ``RawKernel``, CUDA C source):
     - Host-to-device (H2D): Variable-size RGB images are concatenated into a flat 1D
       ``uint8`` buffer ``packed_rgb`` alongside an ``int64`` metadata array
       ``img_meta[b] = [H_b, W_b, byte_offset_b]``, then copied to GPU global memory
       via ``cupy.asarray``.
     - Kernel configuration: ``block = (16, 16, 1)`` (256 threads = 8 warps per block)
       and ``grid = (ceil(out_w / 16), ceil(out_h / 16), batch_size)`` = ``(14, 14, B)``
       for ``224x224``. Mapping ``threadIdx.x -> ox`` (innermost ``W`` axis of ``NCHW``)
       gives coalesced stride-1 global memory writes per warp.
     - Synchronization & Device-to-host (D2H): ``cupy.asnumpy(d_out)`` transfers the
       normalized ``(B, 3, 224, 224)`` ``float32`` tensor back to host memory, followed
       by ``cupy.cuda.runtime.deviceSynchronize()`` so all kernel + D2H work is complete
       before timing stops.
   * CPU path (``preprocess_batch_cpu``):
     - Vectorized NumPy implementation of the exact same pixel-center bilinear
       interpolation and ``(pixel / 255.0 - mean) / std`` formula.

3. Deepfake classification:
   * Pretrained Hugging Face Vision Transformer:
     ``dima806/deepfake_vs_real_image_detection`` (Apache-2.0, ViT-Base 224x224).
   * GPU status is strictly ``torch.cuda.is_available()`` (inference on GPU).
   * If GPU inference is available but only the CuPy kernel backend fails, the real
     exception text is shown in the banner and preprocessing is explicitly labeled CPU
     (never GPU).
   * If ``torch``/``transformers`` are unavailable, no heuristic score is substituted:
     results are reported explicitly as ``unavailable`` with an error reason.
   * CPU outputs are NEVER labeled as GPU outputs.
"""

from __future__ import annotations

import hashlib
import io
import math
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

HF_MODEL_ID = "dima806/deepfake_vs_real_image_detection"
HF_MODEL_URL = "https://huggingface.co/dima806/deepfake_vs_real_image_detection"
HF_MODEL_LICENSE = "Apache-2.0"
INPUT_SIZE = (224, 224)  # (out_h, out_w)
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)

DEFAULT_THRESHOLD = 50.0
DEFAULT_UNCERTAIN_BAND = 10.0
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}

CPU_FALLBACK_BANNER = "CPU fallback: does not satisfy the CUDA requirement"
SCORE_DISCLAIMER = (
    "Deepfake likelihood (0–100%) is a probabilistic model output, NOT the percentage "
    "of manipulated pixels and NOT proof of authenticity or manipulation."
)

# CUDA C source compiled via cupy.RawKernel (explicit 3D grid/block launch)
_RESIZE_NORMALIZE_CUDA_SRC = r"""
extern "C" __global__
void resize_normalize_bilinear(
    const unsigned char* __restrict__ d_packed,
    const long long* __restrict__ d_meta,
    const float* __restrict__ d_mean,
    const float* __restrict__ d_std,
    const int batch_size,
    const int out_h,
    const int out_w,
    float* __restrict__ d_out
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int b  = blockIdx.z;

    if (b >= batch_size || oy >= out_h || ox >= out_w) {
        return;
    }

    long long in_h   = d_meta[b * 3 + 0];
    long long in_w   = d_meta[b * 3 + 1];
    long long offset = d_meta[b * 3 + 2];

    float fy = (oy + 0.5f) * ((float)in_h / (float)out_h) - 0.5f;
    if (fy < 0.0f) {
        fy = 0.0f;
    } else if (fy > (float)(in_h - 1)) {
        fy = (float)(in_h - 1);
    }

    float fx = (ox + 0.5f) * ((float)in_w / (float)out_w) - 0.5f;
    if (fx < 0.0f) {
        fx = 0.0f;
    } else if (fx > (float)(in_w - 1)) {
        fx = (float)(in_w - 1);
    }

    long long y0 = (long long)floorf(fy);
    long long x0 = (long long)floorf(fx);
    long long y1 = (y0 + 1 < in_h) ? (y0 + 1) : y0;
    long long x1 = (x0 + 1 < in_w) ? (x0 + 1) : x0;

    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    long long base00 = offset + (y0 * in_w + x0) * 3;
    long long base01 = offset + (y0 * in_w + x1) * 3;
    long long base10 = offset + (y1 * in_w + x0) * 3;
    long long base11 = offset + (y1 * in_w + x1) * 3;

    long long plane_size = (long long)out_h * (long long)out_w;
    long long out_base   = (long long)b * 3 * plane_size + (long long)oy * out_w + ox;

    for (int c = 0; c < 3; ++c) {
        float p00 = (float)d_packed[base00 + c];
        float p01 = (float)d_packed[base01 + c];
        float p10 = (float)d_packed[base10 + c];
        float p11 = (float)d_packed[base11 + c];

        float top = (1.0f - wx) * p00 + wx * p01;
        float bot = (1.0f - wx) * p10 + wx * p11;
        float val = ((1.0f - wy) * top + wy * bot) / 255.0f;
        d_out[out_base + (long long)c * plane_size] = (val - d_mean[c]) / d_std[c];
    }
}
"""

_CUDA_BLOCK_2D = (16, 16, 1)
_CACHED_CUPY_KERNEL = None
_CACHED_HF_MODELS: dict[tuple[str, str], tuple[object, int]] = {}


def has_cuda_gpu() -> bool:
    """Return True iff PyTorch CUDA is available (GPU inference status)."""
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def has_torch_transformers() -> bool:
    """Return True if torch and transformers are importable."""
    try:
        import torch  # noqa: F401  # type: ignore[import-not-found]
        import transformers  # noqa: F401  # type: ignore[import-not-found]

        return True
    except Exception:
        return False


def classify_likelihood(
    likelihood_pct: float,
    threshold: float = DEFAULT_THRESHOLD,
    uncertain_band: float = DEFAULT_UNCERTAIN_BAND,
) -> str:
    """Map a 0-100 likelihood percentage to a 3-way decision label around threshold."""
    low = max(0.0, float(threshold) - float(uncertain_band))
    high = min(100.0, float(threshold) + float(uncertain_band))
    if likelihood_pct > high:
        return "likely manipulated"
    if likelihood_pct < low:
        return "likely genuine"
    return "uncertain"


def decode_rgb_image(raw_bytes: bytes) -> tuple[np.ndarray | None, str | None]:
    """Validate and decode raw bytes into a contiguous uint8 RGB array (H, W, 3)."""
    if not raw_bytes:
        return None, "Empty image payload."
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in SUPPORTED_FORMATS:
                return None, f"Unsupported image format '{fmt or 'UNKNOWN'}' (expected PNG, JPEG, WEBP)."
            rgb = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Unreadable or corrupted image: {exc}"

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return None, f"Invalid decoded image dimensions: {rgb.shape}."
    return rgb, None


def preprocess_batch_cpu(
    rgb_images: list[np.ndarray],
    out_size: tuple[int, int] = INPUT_SIZE,
    mean: tuple[float, float, float] = IMAGE_MEAN,
    std: tuple[float, float, float] = IMAGE_STD,
) -> np.ndarray:
    """Vectorized CPU bilinear resize + normalization matching the CuPy CUDA C kernel."""
    out_h, out_w = int(out_size[0]), int(out_size[1])
    batch = len(rgb_images)
    out = np.empty((batch, 3, out_h, out_w), dtype=np.float32)
    if batch == 0:
        return out

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    oy = np.arange(out_h, dtype=np.float32)
    ox = np.arange(out_w, dtype=np.float32)

    for b, img in enumerate(rgb_images):
        in_h, in_w, _ = img.shape
        fy = np.clip((oy + 0.5) * (np.float32(in_h) / np.float32(out_h)) - np.float32(0.5), 0.0, float(in_h - 1))
        fx = np.clip((ox + 0.5) * (np.float32(in_w) / np.float32(out_w)) - np.float32(0.5), 0.0, float(in_w - 1))

        y0 = np.floor(fy).astype(np.int64)
        x0 = np.floor(fx).astype(np.int64)
        y1 = np.minimum(y0 + 1, in_h - 1)
        x1 = np.minimum(x0 + 1, in_w - 1)

        wy = (fy - y0.astype(np.float32)).reshape(out_h, 1, 1)
        wx = (fx - x0.astype(np.float32)).reshape(1, out_w, 1)

        p00 = img[y0[:, None], x0[None, :]].astype(np.float32)
        p01 = img[y0[:, None], x1[None, :]].astype(np.float32)
        p10 = img[y1[:, None], x0[None, :]].astype(np.float32)
        p11 = img[y1[:, None], x1[None, :]].astype(np.float32)

        top = (np.float32(1.0) - wx) * p00 + wx * p01
        bot = (np.float32(1.0) - wx) * p10 + wx * p11
        blended = ((np.float32(1.0) - wy) * top + wy * bot) / np.float32(255.0)
        chw = np.transpose(blended, (2, 0, 1))
        out[b] = (chw - mean_arr) / std_arr

    return out


def _get_cupy_kernel():
    """Compile (once) and return the CuPy RawKernel for bilinear resize + normalize."""
    global _CACHED_CUPY_KERNEL
    if _CACHED_CUPY_KERNEL is not None:
        return _CACHED_CUPY_KERNEL

    import cupy as cp  # type: ignore[import-not-found]

    _CACHED_CUPY_KERNEL = cp.RawKernel(_RESIZE_NORMALIZE_CUDA_SRC, "resize_normalize_bilinear")
    return _CACHED_CUPY_KERNEL


def pack_rgb_batch(rgb_images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-sized uint8 RGB images into a flat 1D buffer + (B, 3) metadata table."""
    if not rgb_images:
        return np.empty(0, dtype=np.uint8), np.empty((0, 3), dtype=np.int64)
    flat_views = []
    meta = np.empty((len(rgb_images), 3), dtype=np.int64)
    offset = 0
    for idx, img in enumerate(rgb_images):
        c_img = np.ascontiguousarray(img, dtype=np.uint8)
        h, w, _ = c_img.shape
        flat = c_img.ravel()
        flat_views.append(flat)
        meta[idx] = (h, w, offset)
        offset += flat.size
    return np.concatenate(flat_views), meta


def preprocess_batch_cuda(
    rgb_images: list[np.ndarray],
    out_size: tuple[int, int] = INPUT_SIZE,
    mean: tuple[float, float, float] = IMAGE_MEAN,
    std: tuple[float, float, float] = IMAGE_STD,
) -> tuple[np.ndarray, dict]:
    """Run the CuPy RawKernel resize+normalize kernel (H2D, explicit grid/block launch, D2H, sync)."""
    import cupy as cp  # type: ignore[import-not-found]

    out_h, out_w = int(out_size[0]), int(out_size[1])
    batch = len(rgb_images)
    if batch == 0:
        return np.empty((0, 3, out_h, out_w), dtype=np.float32), {"grid": (0, 0, 0), "block": _CUDA_BLOCK_2D}

    kernel = _get_cupy_kernel()
    packed_rgb, img_meta = pack_rgb_batch(rgb_images)
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.asarray(std, dtype=np.float32)

    grid = (
        math.ceil(out_w / _CUDA_BLOCK_2D[0]),
        math.ceil(out_h / _CUDA_BLOCK_2D[1]),
        batch,
    )

    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()

    # Host-to-Device (H2D) transfers
    d_packed = cp.asarray(packed_rgb, dtype=cp.uint8)
    d_meta = cp.asarray(img_meta.ravel(), dtype=cp.int64)
    d_mean = cp.asarray(mean_arr, dtype=cp.float32)
    d_std = cp.asarray(std_arr, dtype=cp.float32)
    d_out = cp.empty((batch, 3, out_h, out_w), dtype=cp.float32)

    # Explicit grid/block launch of CUDA C RawKernel
    kernel(
        grid,
        _CUDA_BLOCK_2D,
        (
            d_packed,
            d_meta,
            d_mean,
            d_std,
            np.int32(batch),
            np.int32(out_h),
            np.int32(out_w),
            d_out,
        ),
    )

    # Device-to-Host (D2H) transfer + explicit CUDA synchronization
    host_out = cp.asnumpy(d_out)
    cp.cuda.runtime.deviceSynchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return host_out, {
        "backend": "CuPy RawKernel (CUDA C)",
        "grid": grid,
        "block": _CUDA_BLOCK_2D,
        "preprocess_ms": round(elapsed_ms, 4),
        "h2d_bytes": int(packed_rgb.nbytes + img_meta.nbytes + mean_arr.nbytes + std_arr.nbytes),
        "d2h_bytes": int(host_out.nbytes),
    }


def _load_hf_classifier(model_id: str, device_str: str) -> tuple[object, int]:
    """Lazy-load and cache the Hugging Face image classification model on device_str."""
    key = (model_id, device_str)
    if key in _CACHED_HF_MODELS:
        return _CACHED_HF_MODELS[key]

    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForImageClassification  # type: ignore[import-not-found]

    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.to(torch.device(device_str))
    model.eval()

    fake_idx = 1
    id2label = getattr(model.config, "id2label", {}) or {}
    for idx, label in id2label.items():
        if any(tok in str(label).lower() for tok in ("fake", "manip", "ai", "deepfake", "synthetic")):
            fake_idx = int(idx)
            break

    _CACHED_HF_MODELS[key] = (model, fake_idx)
    return model, fake_idx


def infer_batch_torch(
    batch_nchw: np.ndarray,
    device_str: str = "cuda",
    model_id: str = HF_MODEL_ID,
) -> tuple[np.ndarray, float]:
    """Run Hugging Face ViT inference on ``device_str`` ('cuda' or 'cpu').

    Returns ``(fake_likelihood_pct_array, inference_ms_including_transfers)``.
    """
    import torch  # type: ignore[import-not-found]

    if batch_nchw.shape[0] == 0:
        return np.empty(0, dtype=np.float32), 0.0

    model, fake_idx = _load_hf_classifier(model_id, device_str)
    use_cuda = device_str.startswith("cuda")

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        pixel_values = torch.from_numpy(np.ascontiguousarray(batch_nchw, dtype=np.float32)).to(device_str)
        logits = model(pixel_values=pixel_values).logits
        probs = torch.softmax(logits, dim=-1)[:, fake_idx]
        probs_host = (probs * 100.0).detach().to("cpu").numpy().astype(np.float32)

    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs_host, elapsed_ms


def detect_images(
    items: list[dict],
    threshold: float = DEFAULT_THRESHOLD,
    uncertain_band: float = DEFAULT_UNCERTAIN_BAND,
    force_cpu: bool = False,
    model_id: str = HF_MODEL_ID,
) -> dict:
    """Run deepfake assessment on ``items`` (each ``{'id': str, 'bytes': bytes, ...}``).

    - GPU status equals ``torch.cuda.is_available()`` (inference on GPU).
    - If GPU inference is active and only the CuPy RawKernel backend fails, the real
      exception text is surfaced in ``banner`` and preprocessing is labeled CPU.
    - Never silently substitutes an ELA heuristic when torch/transformers are missing.
    - Never labels CPU execution as GPU execution.
    """
    use_cuda = (not force_cpu) and has_cuda_gpu()
    has_hf = has_torch_transformers()

    preprocess_device = "cpu"
    inference_device = "cuda" if (use_cuda and has_hf) else "cpu"
    kernel_error: str | None = None

    if not has_hf:
        device = "cpu"
        backend = "CPU (inference unavailable — torch/transformers not installed)"
        active_model_name = f"unavailable (install requirements-gpu.txt for {model_id})"
        banner = (
            f"{CPU_FALLBACK_BANNER} — torch/transformers not installed; "
            "deepfake inference is unavailable (no heuristic substituted)."
        )
    elif use_cuda:
        device = "cuda"
        preprocess_device = "cuda"
        backend = "GPU (CuPy RawKernel CUDA C + PyTorch CUDA Hugging Face ViT)"
        active_model_name = model_id
        banner = None
    else:
        device = "cpu"
        backend = "CPU (NumPy bilinear + PyTorch CPU Hugging Face ViT)"
        active_model_name = model_id
        banner = CPU_FALLBACK_BANNER

    valid_indices: list[int] = []
    valid_rgbs: list[np.ndarray] = []
    records: list[dict] = []

    for idx, item in enumerate(items):
        raw = item.get("bytes")
        item_id = str(item.get("id", f"item_{idx}"))
        sha256 = hashlib.sha256(raw).hexdigest() if isinstance(raw, (bytes, bytearray)) and raw else None
        if not isinstance(raw, (bytes, bytearray)):
            records.append({
                "id": item_id,
                "sha256": sha256,
                "status": "error",
                "error": "Missing image bytes.",
                "likelihood_pct": None,
                "label": "unsupported/unreadable",
                "threshold": float(threshold),
                "uncertain_band": float(uncertain_band),
                "model_name": active_model_name,
                "device": device,
                "preprocess_device": preprocess_device,
                "inference_device": inference_device,
            })
            continue

        rgb, err = decode_rgb_image(bytes(raw))
        if err is not None or rgb is None:
            records.append({
                "id": item_id,
                "sha256": sha256,
                "status": "error",
                "error": err or "Invalid image.",
                "likelihood_pct": None,
                "label": "unsupported/unreadable",
                "threshold": float(threshold),
                "uncertain_band": float(uncertain_band),
                "model_name": active_model_name,
                "device": device,
                "preprocess_device": preprocess_device,
                "inference_device": inference_device,
            })
            continue

        if not has_hf:
            records.append({
                "id": item_id,
                "sha256": sha256,
                "status": "error",
                "error": "torch/transformers not installed; install requirements-gpu.txt to run the HF ViT model.",
                "likelihood_pct": None,
                "label": "unavailable",
                "threshold": float(threshold),
                "uncertain_band": float(uncertain_band),
                "model_name": active_model_name,
                "device": "cpu",
                "preprocess_device": "cpu",
                "inference_device": "cpu",
            })
            continue

        valid_indices.append(idx)
        valid_rgbs.append(rgb)
        records.append({
            "id": item_id,
            "sha256": sha256,
            "status": "ok",
            "error": None,
            "likelihood_pct": None,
            "label": None,
            "threshold": float(threshold),
            "uncertain_band": float(uncertain_band),
            "model_name": active_model_name,
            "device": device,
            "preprocess_device": preprocess_device,
            "inference_device": inference_device,
        })

    preprocess_ms = 0.0
    inference_ms = 0.0
    kernel_meta: dict = {}

    if valid_rgbs and has_hf:
        if device == "cuda":
            try:
                batch_nchw, kernel_meta = preprocess_batch_cuda(valid_rgbs)
                preprocess_ms = float(kernel_meta["preprocess_ms"])
                preprocess_device = "cuda"
            except Exception as exc:
                kernel_error = f"{exc.__class__.__name__}: {exc}"
                preprocess_device = "cpu"
                t0 = time.perf_counter()
                batch_nchw = preprocess_batch_cpu(valid_rgbs)
                preprocess_ms = (time.perf_counter() - t0) * 1000.0
                backend = (
                    "Preprocessing: CPU (NumPy fallback — CuPy RawKernel failed) | "
                    "Inference: GPU (PyTorch CUDA Hugging Face ViT)"
                )
                banner = (
                    "Preprocessing ran on CPU (NOT GPU) because CuPy RawKernel failed: "
                    f"{kernel_error}"
                )
                for rec_idx in valid_indices:
                    records[rec_idx]["preprocess_device"] = "cpu"

            scores, inference_ms = infer_batch_torch(batch_nchw, device_str="cuda", model_id=model_id)
        else:
            t0 = time.perf_counter()
            batch_nchw = preprocess_batch_cpu(valid_rgbs)
            preprocess_ms = (time.perf_counter() - t0) * 1000.0
            scores, inference_ms = infer_batch_torch(batch_nchw, device_str="cpu", model_id=model_id)

        for pos, rec_idx in enumerate(valid_indices):
            pct = round(float(scores[pos]), 2)
            records[rec_idx]["likelihood_pct"] = pct
            records[rec_idx]["label"] = classify_likelihood(pct, threshold=threshold, uncertain_band=uncertain_band)

    return {
        "device": device,
        "is_cuda": device == "cuda",
        "preprocess_device": preprocess_device,
        "inference_device": inference_device,
        "kernel_error": kernel_error,
        "backend": backend,
        "model_name": active_model_name,
        "hf_model_id": model_id,
        "threshold": float(threshold),
        "uncertain_band": float(uncertain_band),
        "banner": banner,
        "disclaimer": SCORE_DISCLAIMER,
        "preprocess_ms": round(preprocess_ms, 4),
        "inference_ms": round(inference_ms, 4),
        "kernel_meta": kernel_meta,
        "results": records,
    }
