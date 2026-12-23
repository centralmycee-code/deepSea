"""CPU vs CUDA GPU benchmark for deepfake preprocessing (CuPy RawKernel) & ViT inference.

Requirements enforced:
- Uses the exact same images for CPU and GPU.
- Runs an untimed warm-up pass before timed trials (compiles CuPy CUDA C kernel & caches weights).
- Runs at least 3 timed trials, recording median times for:
    (a) preprocessing (including H2D and D2H transfers + cupy.cuda.runtime.deviceSynchronize())
    (b) inference     (including H2D and D2H transfers + torch.cuda.synchronize())
- Uses data/eval_samples/ if present (and reports real/fake accuracy when organized under
  real/ and fake/ subfolders), otherwise uses the qualifying scan matches from data/corpora/.
- Writes results/cuda_bench.csv and results/gpu_evidence.txt.
- Exits immediately with a clear error message if no CUDA GPU is available and NEVER writes
  fabricated or copied numbers.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS_DIR = ROOT / "results"
CSV_OUT = RESULTS_DIR / "cuda_bench.csv"
EVIDENCE_OUT = RESULTS_DIR / "gpu_evidence.txt"
EVAL_SAMPLES_DIR = ROOT / "data" / "eval_samples"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _collect_eval_samples() -> list[tuple[str, bytes, str | None]]:
    if not EVAL_SAMPLES_DIR.exists():
        return []
    found: list[tuple[str, bytes, str | None]] = []
    for p in sorted(EVAL_SAMPLES_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        parent = p.parent.name.lower()
        truth = "fake" if "fake" in parent else ("real" if "real" in parent else None)
        found.append((p.relative_to(ROOT).as_posix(), p.read_bytes(), truth))
    return found


def _collect_qualifying_matches() -> list[tuple[str, bytes, str | None]]:
    from deepguard.corpora import CORPORA_DIR
    from deepguard.search_mpi import fingerprint_bytes, load_sources, run_search

    if not (CORPORA_DIR / "ground_truth.json").exists():
        from deepguard.seeder import seed_demo

        seed_demo()
    qfp = fingerprint_bytes((CORPORA_DIR / "query" / "query.png").read_bytes())
    scan = run_search(qfp, load_sources(CORPORA_DIR), CORPORA_DIR)
    items: list[tuple[str, bytes, str | None]] = []
    for r in scan["results"]:
        if r.get("qualifies") and r.get("status") == "match":
            path = CORPORA_DIR / r["rel"]
            items.append((r["rel"], path.read_bytes(), None))
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=5, help="number of timed trials (minimum 3)")
    ap.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="multiply image batch by N (explicitly recorded in cuda_bench.csv)",
    )
    ap.add_argument("--threshold", type=float, default=50.0)
    args = ap.parse_args(argv)

    if args.trials < 3:
        print("ERROR: --trials must be at least 3.", file=sys.stderr)
        return 2

    from deepguard.detector_cuda import (
        HF_MODEL_ID,
        decode_rgb_image,
        has_cuda_gpu,
        has_torch_transformers,
        infer_batch_torch,
        preprocess_batch_cpu,
        preprocess_batch_cuda,
    )

    if not has_cuda_gpu() or not has_torch_transformers():
        print(
            "ERROR: No CUDA GPU (or torch/transformers GPU stack) detected on this machine.\n"
            "benchmarks/bench_cuda.py requires a real NVIDIA CUDA GPU and refuses to write "
            "fabricated or copied benchmark numbers. Run this script on Google Colab (T4 GPU).",
            file=sys.stderr,
        )
        return 1

    try:
        import cupy as cp  # type: ignore[import-not-found]
    except Exception as exc:
        print(
            f"ERROR: CuPy RawKernel backend failed to import ({exc.__class__.__name__}: {exc}).\n"
            "Install cupy-cuda12x from requirements-gpu.txt before running the GPU preprocessing benchmark.",
            file=sys.stderr,
        )
        return 1

    import numpy as np
    import torch  # type: ignore[import-not-found]

    eval_items = _collect_eval_samples()
    if eval_items:
        source_label = "data/eval_samples"
        raw_items = eval_items
    else:
        source_label = "qualifying_scan_matches (SIMULATED non-face corpus)"
        raw_items = _collect_qualifying_matches()

    decoded_rgbs = []
    truths: list[str | None] = []
    names: list[str] = []
    for name, raw, truth in raw_items:
        rgb, err = decode_rgb_image(raw)
        if err is None and rgb is not None:
            decoded_rgbs.append(rgb)
            truths.append(truth)
            names.append(name)

    if not decoded_rgbs:
        print("ERROR: No valid images available to benchmark.", file=sys.stderr)
        return 1

    repeat = max(1, int(args.repeat))
    batch_rgbs = decoded_rgbs * repeat
    batch_size = len(batch_rgbs)

    print(
        f"CUDA device: {torch.cuda.get_device_name(0)} | source={source_label} | "
        f"unique={len(decoded_rgbs)} repeat=x{repeat} batch={batch_size} trials={args.trials}"
    )

    # ---- Untimed warm-up (compiles CuPy CUDA C RawKernel + loads HF ViT weights on CPU and CUDA)
    cpu_warm = preprocess_batch_cpu(batch_rgbs)
    cpu_scores_warm, _ = infer_batch_torch(cpu_warm, device_str="cpu", model_id=HF_MODEL_ID)

    try:
        gpu_warm, warm_meta = preprocess_batch_cuda(batch_rgbs)
    except Exception as exc:
        print(
            f"ERROR: CuPy RawKernel execution failed ({exc.__class__.__name__}: {exc}).\n"
            "Refusing to label CPU preprocessing as GPU preprocessing.",
            file=sys.stderr,
        )
        return 1
    gpu_scores_warm, _ = infer_batch_torch(gpu_warm, device_str="cuda", model_id=HF_MODEL_ID)

    max_preproc_diff = float(np.max(np.abs(cpu_warm - gpu_warm)))
    max_score_diff = float(np.max(np.abs(cpu_scores_warm - gpu_scores_warm)))

    # ---- Timed CPU trials
    cpu_pre_ms: list[float] = []
    cpu_inf_ms: list[float] = []
    for _ in range(args.trials):
        t0 = time.perf_counter()
        c_batch = preprocess_batch_cpu(batch_rgbs)
        cpu_pre_ms.append((time.perf_counter() - t0) * 1000.0)

        _, inf_ms = infer_batch_torch(c_batch, device_str="cpu", model_id=HF_MODEL_ID)
        cpu_inf_ms.append(inf_ms)

    # ---- Timed CUDA GPU trials (explicit synchronize around both stages, including H2D/D2H)
    gpu_pre_ms: list[float] = []
    gpu_inf_ms: list[float] = []
    for _ in range(args.trials):
        cp.cuda.runtime.deviceSynchronize()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g_batch, kmeta = preprocess_batch_cuda(batch_rgbs)
        cp.cuda.runtime.deviceSynchronize()
        torch.cuda.synchronize()
        gpu_pre_ms.append((time.perf_counter() - t0) * 1000.0)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        g_scores, _ = infer_batch_torch(g_batch, device_str="cuda", model_id=HF_MODEL_ID)
        torch.cuda.synchronize()
        gpu_inf_ms.append((time.perf_counter() - t1) * 1000.0)

    cpu_pre_med = statistics.median(cpu_pre_ms)
    cpu_inf_med = statistics.median(cpu_inf_ms)
    cpu_tot_med = statistics.median([a + b for a, b in zip(cpu_pre_ms, cpu_inf_ms)])

    gpu_pre_med = statistics.median(gpu_pre_ms)
    gpu_inf_med = statistics.median(gpu_inf_ms)
    gpu_tot_med = statistics.median([a + b for a, b in zip(gpu_pre_ms, gpu_inf_ms)])

    # Optional accuracy evaluation when data/eval_samples/{real,fake} labels exist
    labeled = [(n, float(gpu_scores_warm[i]), truths[i]) for i, n in enumerate(names) if truths[i] is not None]
    acc_note = "n/a (unlabeled or synthetic non-face images)"
    if labeled:
        correct = sum(
            1
            for _, sc, tr in labeled
            if (sc >= args.threshold and tr == "fake") or (sc < args.threshold and tr == "real")
        )
        acc_note = f"{correct}/{len(labeled)} ({100.0 * correct / len(labeled):.1f}%) at threshold={args.threshold}%"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "device": "CPU",
            "device_name": "CPU (NumPy + PyTorch CPU)",
            "model_id": HF_MODEL_ID,
            "image_source": source_label,
            "unique_images": len(decoded_rgbs),
            "repeat_factor": repeat,
            "batch_size": batch_size,
            "trials": args.trials,
            "median_preprocess_ms": round(cpu_pre_med, 4),
            "median_inference_ms": round(cpu_inf_med, 4),
            "median_total_ms": round(cpu_tot_med, 4),
            "preprocess_speedup_vs_cpu": 1.0,
            "inference_speedup_vs_cpu": 1.0,
            "total_speedup_vs_cpu": 1.0,
            "preprocess_trials_ms": ";".join(f"{x:.3f}" for x in cpu_pre_ms),
            "inference_trials_ms": ";".join(f"{x:.3f}" for x in cpu_inf_ms),
        },
        {
            "device": "CUDA_GPU",
            "device_name": torch.cuda.get_device_name(0),
            "model_id": HF_MODEL_ID,
            "image_source": source_label,
            "unique_images": len(decoded_rgbs),
            "repeat_factor": repeat,
            "batch_size": batch_size,
            "trials": args.trials,
            "median_preprocess_ms": round(gpu_pre_med, 4),
            "median_inference_ms": round(gpu_inf_med, 4),
            "median_total_ms": round(gpu_tot_med, 4),
            "preprocess_speedup_vs_cpu": round(cpu_pre_med / max(gpu_pre_med, 1e-9), 3),
            "inference_speedup_vs_cpu": round(cpu_inf_med / max(gpu_inf_med, 1e-9), 3),
            "total_speedup_vs_cpu": round(cpu_tot_med / max(gpu_tot_med, 1e-9), 3),
            "preprocess_trials_ms": ";".join(f"{x:.3f}" for x in gpu_pre_ms),
            "inference_trials_ms": ";".join(f"{x:.3f}" for x in gpu_inf_ms),
        },
    ]

    with CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
        smi_out = smi.stdout.strip() if smi.returncode == 0 else f"nvidia-smi error: {smi.stderr}"
    except Exception as exc:
        smi_out = f"nvidia-smi unavailable: {exc}"

    ts_utc = datetime.now(timezone.utc).isoformat()
    evidence_lines = [
        "DeepGuard CUDA GPU Execution Evidence",
        "=====================================",
        f"UTC Timestamp:             {ts_utc}",
        f"PyTorch Device Name:       {torch.cuda.get_device_name(0)}",
        f"PyTorch Version:           {torch.__version__}",
        f"CUDA Runtime Version:      {torch.version.cuda}",
        f"CuPy Version:              {cp.__version__}",
        f"Kernel Backend:            {warm_meta.get('backend', 'CuPy RawKernel (CUDA C)')}",
        f"HF Classifier Model:       {HF_MODEL_ID}",
        f"Kernel Grid / Block:       grid={warm_meta.get('grid')} block={warm_meta.get('block')}",
        f"H2D / D2H Preprocess Bytes:{warm_meta.get('h2d_bytes')} / {warm_meta.get('d2h_bytes')}",
        f"Image Source:              {source_label}",
        f"Batch Size (repeat):       {batch_size} (unique={len(decoded_rgbs)}, repeat=x{repeat})",
        f"Timed Trials:              {args.trials} (after 1 warm-up pass)",
        f"Max |CPU - GPU| Preproc:   {max_preproc_diff:.6e}",
        f"Max |CPU - GPU| Score(%):  {max_score_diff:.6e}",
        f"Eval Samples Accuracy:     {acc_note}",
        "",
        "--- nvidia-smi ---",
        smi_out,
        "",
    ]
    EVIDENCE_OUT.write_text("\n".join(evidence_lines), encoding="utf-8")

    for r in rows:
        print(
            f"[{r['device']}] preproc={r['median_preprocess_ms']:.3f}ms "
            f"infer={r['median_inference_ms']:.3f}ms total={r['median_total_ms']:.3f}ms "
            f"speedup={r['total_speedup_vs_cpu']}x"
        )
    print(f"Wrote {CSV_OUT} and {EVIDENCE_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
