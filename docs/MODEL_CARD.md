# DeepGuard Model Card & CUDA Preprocessing Kernel Documentation

## 1. Pretrained Deepfake Classifier

| Field | Value |
|---|---|
| **Model Name / ID** | `dima806/deepfake_vs_real_image_detection` |
| **Source URL** | https://huggingface.co/dima806/deepfake_vs_real_image_detection |
| **Backbone Architecture** | `google/vit-base-patch16-224-in21k` (Vision Transformer, ~85.8M parameters) |
| **License** | Apache-2.0 |
| **Input Tensor Shape** | `(N, 3, 224, 224)` (`NCHW`, `float32`, RGB channel order) |
| **Normalization** | `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]` (`(pixel / 255.0 - mean) / std`, range `[-1.0, 1.0]`) |
| **Label Mapping (`id2label`)** | `0: "Real"`, `1: "Fake"` |
| **Reported Output** | `likelihood_pct = softmax(logits)[1] * 100.0` (`0–100%`) |

### Decision Rule & Configurable Threshold

DeepGuard maps `likelihood_pct` (`0–100%`) to three decision labels using a configurable threshold $T$ (default `50%`) and an uncertainty half-band $B$ (default `±10%`):

- `likelihood_pct < T - B` $\rightarrow$ **`likely genuine`**
- `T - B <= likelihood_pct <= T + B` $\rightarrow$ **`uncertain`**
- `likelihood_pct > T + B` $\rightarrow$ **`likely manipulated`**

Unreadable, corrupted, or unsupported image formats (anything outside `PNG`, `JPEG`, `WEBP`) are caught explicitly and labeled **`unsupported/unreadable`** with an error reason rather than crashing the batch.

---

## 2. CuPy RawKernel CUDA C Preprocessing (`deepguard/detector_cuda.py`)

Before ViT classification, variable-resolution RGB images must be bilinearly resized to `224 x 224` and channel-normalized into a contiguous `NCHW` `float32` batch tensor. DeepGuard implements this as a CUDA C kernel (`resize_normalize_bilinear`) compiled and launched via `cupy.RawKernel`.

### Batch Packing & Memory Transfers

1. **Host Packing (`pack_rgb_batch`)**:
   - Because candidate images have different resolutions `(H_b, W_b, 3)`, all decoded RGB `uint8` arrays in the batch are concatenated into one flat 1D buffer `packed_rgb` (`uint8`) accompanied by an `int64` metadata table `img_meta` of shape `(B, 3)` storing `[in_h, in_w, byte_offset]` per image.
2. **Host-to-Device (`H2D`)**:
   - `d_packed = cp.asarray(packed_rgb, dtype=cp.uint8)`
   - `d_meta = cp.asarray(img_meta.ravel(), dtype=cp.int64)`
   - `d_mean = cp.asarray(mean_f32, dtype=cp.float32)` and `d_std = cp.asarray(std_f32, dtype=cp.float32)`
   - `d_out = cp.empty((B, 3, 224, 224), dtype=cp.float32)` allocated on device.
3. **Device-to-Host (`D2H`)**:
   - After explicit `kernel(grid, block, (...))` launch, `host_out = cp.asnumpy(d_out)` copies the `(B, 3, 224, 224)` normalized `float32` array from GPU global memory to host RAM.
   - During PyTorch CUDA inference (`infer_batch_torch`), `torch.from_numpy(batch_nchw).to("cuda")` transfers the normalized tensor H2D into PyTorch's CUDA tensor memory, runs ViT forward + `softmax`, and transfers the `B` scalar probabilities D2H via `.to("cpu").numpy()`.

### Grid & Block Configuration (and Why)

- **Thread Block**: `block = (16, 16, 1)` $\rightarrow$ `256` threads per block (`8` warps of `32` threads).
  - **Why**: 256 threads/block achieves high SM warp occupancy on NVIDIA Turing GPUs (such as Colab's Tesla T4, Compute Capability 7.5, max 1024 threads/block) while keeping per-thread register usage low enough to avoid register spilling.
- **Grid**: `grid = (ceil(out_w / 16), ceil(out_h / 16), B)` $\rightarrow$ `(14, 14, B)` for `224 x 224`.
  - **Why**:
    - `224` is an exact multiple of `16` (`14 * 16 = 224`), so there is zero boundary thread divergence along `x` and `y` for standard `224 x 224` ViT inputs (boundary guards remain in place for arbitrary `out_h, out_w`).
    - Mapping `threadIdx.x -> ox` (the innermost `W` dimension of `d_out[b, c, oy, ox]`) guarantees **coalesced stride-1 global memory writes** across threads within each warp.
    - Mapping `blockIdx.z -> b` processes all `B` images in a single kernel launch regardless of individual source image dimensions.

### Synchronization Points

- **CuPy RawKernel CUDA C preprocessing**:
  - `cupy.cuda.runtime.deviceSynchronize()` is called **before** starting the preprocessing timer and **immediately after** `cp.asnumpy(d_out)`, ensuring asynchronous H2D copies, kernel execution, and D2H copies have completely finished on the GPU before elapsed time is recorded.
- **PyTorch CUDA inference**:
  - `torch.cuda.synchronize()` is called **before** starting the inference timer and **after** `.to("cpu").numpy()`, ensuring asynchronous CUDA kernel launches and H2D/D2H transfers are fully accounted for in wall-clock timing.

### GPU Status & Fallback Honesty

- GPU availability is determined strictly by `torch.cuda.is_available()` (PyTorch CUDA inference).
- If PyTorch CUDA inference is available but only the CuPy `RawKernel` backend fails (missing package or runtime compile error), the **real exception text** is shown in the banner and preprocessing is explicitly labeled **`CPU`** (`preprocess_device = "cpu"`), never GPU.
- When `torch`/`transformers` are not installed, DeepGuard never substitutes a heuristic (e.g., ELA) score; items are reported explicitly as `unavailable`.

---

## 3. Limitations, CPU Fallback & Honesty Notes

1. **Score Interpretation**:
   - The `0–100%` deepfake likelihood is a classifier softmax probability (`P(Fake)`), **not** the percentage of manipulated pixels in an image and **not** proof of authenticity or forgery.
2. **CPU Fallback Policy**:
   - When no CUDA GPU is detected, DeepGuard displays the explicit warning:
     > `CPU fallback: does not satisfy the CUDA requirement`
   - CPU runs are always labeled `device = "cpu"` and are never presented as GPU results. `benchmarks/bench_cuda.py` refuses to write benchmark files when no CUDA GPU is available.
3. **Synthetic Corpus Honesty Note**:
   - For ethical and privacy reasons, `data/corpora/` contains **synthetic Pillow drawings** (gradients, geometric shapes, noise, and `"SIMULATED"` text — **no real people**).
   - Because `dima806/deepfake_vs_real_image_detection` was trained on photographs of human faces, **its classification scores on the synthetic non-face corpus images are not meaningful for real-world detection accuracy**; on synthetic images they exercise and benchmark the real CUDA preprocessing + ViT inference pipeline.
4. **Optional Real/Fake Face Accuracy Check (`data/eval_samples/`)**:
   - You may place a small set of consented or openly licensed real and fake face images in `data/eval_samples/` (git-ignored so personal/face images are never committed), optionally organized into `data/eval_samples/real/` and `data/eval_samples/fake/`.
   - When `data/eval_samples/` contains images, `benchmarks/bench_cuda.py` automatically benchmarks on those images (and reports classification accuracy if `real/` and `fake/` subfolders are present); otherwise it uses the qualifying scan matches from `data/corpora/`.
5. **Concept Drift**:
   - As noted on the upstream Hugging Face model card, classifiers trained on earlier GAN/deepfake datasets can exhibit concept drift on newer diffusion models; human forensic review is always required.
