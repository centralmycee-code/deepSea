"""MPI strong-scaling benchmark for deepguard.search_mpi (SIMULATED corpora).

The corpora are small (~45 files), so --repeat N multiplies the candidate list
N times (each copy is really re-read and re-hashed) to make timing differences
measurable. The repeat factor is written into every CSV row; do not hide it.

Colab (one run per rank count, then aggregate):
    for N in 1 2 4; do mpirun --allow-run-as-root --oversubscribe -np $N \
        python benchmarks/bench_mpi.py --repeat 50; done
    python benchmarks/bench_mpi.py --aggregate

Or let the driver launch mpirun for 1, 2, 4 ranks:
    python benchmarks/bench_mpi.py --driver --repeat 50
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
RAW = RESULTS / "mpi_bench_raw.jsonl"
CSV_OUT = RESULTS / "mpi_bench.csv"


def worker(repeat: int, trials: int) -> None:
    from deepguard.corpora import CORPORA_DIR
    from deepguard.search_mpi import fingerprint_bytes, get_comm, load_sources, run_search

    bundle = get_comm()
    comm = bundle[0]
    rank, size = comm.Get_rank(), comm.Get_size()
    qfp = cands = None
    if rank == 0:
        if not (CORPORA_DIR / "ground_truth.json").exists():
            from deepguard.seeder import seed_demo

            seed_demo()
        qfp = fingerprint_bytes((CORPORA_DIR / "query" / "query.png").read_bytes())
        cands = load_sources()
    times, runs = [], []
    for _ in range(trials):
        res = run_search(qfp, cands, CORPORA_DIR, repeat=repeat, comm_bundle=bundle)
        if rank == 0:
            times.append(res["wall_time_s"])
            runs.append(res)
    if rank != 0:
        return
    med = statistics.median(times)
    med_run = runs[times.index(sorted(times)[len(times) // 2])]
    rec = {
        "ranks": size, "repeat": repeat, "backend": res["backend"],
        "candidates_unique": len(cands), "candidates_processed": res["items_processed"],
        "trial_times_s": times, "median_wall_s": med,
        "per_rank_items": [p["items"] for p in med_run["per_rank"]],
        "per_rank_time_s": [p["compute_s"] for p in med_run["per_rank"]],
    }
    RESULTS.mkdir(exist_ok=True)
    with RAW.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(f"ranks={size} repeat=x{repeat} ({rec['candidates_processed']} items) "
          f"trials={[round(t, 4) for t in times]} median={med:.4f}s")


def aggregate() -> list[dict]:
    recs = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest: dict[int, dict] = {}
    for r in recs:
        latest[r["ranks"]] = r
    if 1 not in latest:
        raise SystemExit("Need a ranks=1 run for speedup baseline.")
    repeat = latest[1]["repeat"]
    t1 = latest[1]["median_wall_s"]
    rows = []
    for p in sorted(latest):
        r = latest[p]
        if r["repeat"] != repeat:
            print(f"skipping ranks={p}: repeat x{r['repeat']} != baseline x{repeat}")
            continue
        s = t1 / r["median_wall_s"]
        rows.append({
            "ranks": p,
            "repeat_factor": repeat,
            "candidates_unique": r["candidates_unique"],
            "candidates_processed": r["candidates_processed"],
            **{f"trial_{i + 1}_s": round(t, 6) for i, t in enumerate(r["trial_times_s"])},
            "median_wall_s": round(r["median_wall_s"], 6),
            "speedup": round(s, 3),
            "efficiency_pct": round(s / p * 100, 1),
            "per_rank_items": ";".join(map(str, r["per_rank_items"])),
            "per_rank_time_s": ";".join(f"{x:.4f}" for x in r["per_rank_time_s"]),
            "backend": r["backend"],
            "note": f"candidate list multiplied x{repeat} via --repeat (SIMULATED corpora)",
        })
    RESULTS.mkdir(exist_ok=True)
    with CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"p={r['ranks']} median={r['median_wall_s']}s S={r['speedup']} E={r['efficiency_pct']}% "
              f"items/rank={r['per_rank_items']} (repeat x{r['repeat_factor']})")
    print(f"wrote {CSV_OUT}")
    return rows


def driver(ranks: list[int], repeat: int, trials: int) -> None:
    RAW.unlink(missing_ok=True)
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    for p in ranks:
        if launcher is None:
            if p != 1:
                print(f"ranks={p}: SKIPPED (no mpirun/mpiexec found)")
                continue
            worker(repeat, trials)
            continue
        cmd = [launcher]
        if Path(launcher).stem.lower() == "mpirun":
            cmd += ["--allow-run-as-root", "--oversubscribe"]
        cmd += ["-np", str(p), sys.executable, __file__, "--repeat", str(repeat), "--trials", str(trials)]
        subprocess.run(cmd, check=True, cwd=ROOT)
    aggregate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1, help="multiply candidate list (labelled in output)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--ranks", default="1,2,4")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    elif a.driver:
        driver([int(x) for x in a.ranks.split(",")], a.repeat, a.trials)
    else:
        worker(a.repeat, a.trials)
