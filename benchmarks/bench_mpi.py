"""MPI strong-scaling benchmark for deepguard.search_mpi (SIMULATED corpora + optional LIVE URL mode).

1. Default deterministic offline benchmark (SIMULATED corpora):
   The corpora are small (~45 files), so --repeat N multiplies the candidate list N times
   (each copy is genuinely re-read and re-hashed) to make timing differences measurable.
   The repeat factor is written into every CSV row.

   Colab:
       python benchmarks/bench_mpi.py --driver --repeat 50

2. Optional I/O-bound live-URL fetching benchmark (--live-openverse "<keywords>"):
   Only runs when --offline is NOT set. Rank 0 discovers public-licensed thumbnail URLs
   from Openverse once, Scatterv partitions the URLs across MPI ranks, and each rank
   fetches and fingerprints its own slice in RAM. If the network or API is unreachable,
   the benchmark logs a clear skip notice and exits with code 0 (never fails offline).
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
LIVE_RAW = RESULTS / "mpi_live_bench_raw.jsonl"
LIVE_CSV_OUT = RESULTS / "mpi_live_url_bench.csv"
LIVE_URLS_CACHE = RESULTS / "mpi_live_candidates_cache.json"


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
        "ranks": size,
        "repeat": repeat,
        "backend": res["backend"],
        "candidates_unique": len(cands),
        "candidates_processed": res["items_processed"],
        "trial_times_s": times,
        "median_wall_s": med,
        "per_rank_items": [p["items"] for p in med_run["per_rank"]],
        "per_rank_time_s": [p["compute_s"] for p in med_run["per_rank"]],
    }
    RESULTS.mkdir(exist_ok=True)
    with RAW.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(
        f"ranks={size} repeat=x{repeat} ({rec['candidates_processed']} items) "
        f"trials={[round(t, 4) for t in times]} median={med:.4f}s"
    )


def live_worker(trials: int, candidates_file: Path) -> int:
    """MPI worker for I/O-bound live URL fetching benchmark (never fails when offline)."""
    from deepguard.corpora import CORPORA_DIR
    from deepguard.search_mpi import fingerprint_bytes, get_comm, run_search

    bundle = get_comm()
    comm = bundle[0]
    rank, size = comm.Get_rank(), comm.Get_size()
    qfp = cands = None
    skip_msg = None
    if rank == 0:
        if not (CORPORA_DIR / "ground_truth.json").exists():
            from deepguard.seeder import seed_demo

            seed_demo()
        qfp = fingerprint_bytes((CORPORA_DIR / "query" / "query.png").read_bytes())
        if not candidates_file.exists():
            skip_msg = "Live URL cache not present; skipping live benchmark."
        else:
            cands = json.loads(candidates_file.read_text(encoding="utf-8"))
            if not cands:
                skip_msg = "0 live URLs discovered (offline or API unavailable); skipping live benchmark."

    skip_msg = comm.bcast(skip_msg, root=0)
    if skip_msg:
        if rank == 0:
            print(f"[LIVE-URL BENCH SKIPPED] {skip_msg}")
        return 0

    times, io_times, runs = [], [], []
    for _ in range(trials):
        res = run_search(qfp, cands, CORPORA_DIR, repeat=1, comm_bundle=bundle)
        if rank == 0:
            times.append(res["wall_time_s"])
            io_times.append(res["timing"]["max_remote_io_s"])
            runs.append(res)
    if rank != 0:
        return 0

    med = statistics.median(times)
    med_io = statistics.median(io_times)
    med_run = runs[times.index(sorted(times)[len(times) // 2])]
    inacc = med_run["summary"]["total"]["inaccessible"]
    rec = {
        "ranks": size,
        "backend": med_run["backend"],
        "live_urls": len(cands),
        "inaccessible_urls": inacc,
        "trial_wall_s": times,
        "median_wall_s": med,
        "median_remote_io_s": med_io,
        "per_rank_items": [p["remote_url_items"] for p in med_run["per_rank"]],
        "per_rank_remote_io_s": [p["remote_io_s"] for p in med_run["per_rank"]],
    }
    RESULTS.mkdir(exist_ok=True)
    with LIVE_RAW.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(
        f"[LIVE-URL] ranks={size} urls={len(cands)} (inaccessible={inacc}) "
        f"median_wall={med:.4f}s median_remote_io={med_io:.4f}s"
    )
    return 0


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
        s = t1 / max(r["median_wall_s"], 1e-9)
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
        print(
            f"p={r['ranks']} median={r['median_wall_s']}s S={r['speedup']} E={r['efficiency_pct']}% "
            f"items/rank={r['per_rank_items']} (repeat x{r['repeat_factor']})"
        )
    print(f"wrote {CSV_OUT}")
    return rows


def aggregate_live() -> list[dict]:
    if not LIVE_RAW.exists():
        return []
    recs = [json.loads(line) for line in LIVE_RAW.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not recs:
        return []
    latest = {r["ranks"]: r for r in recs}
    t1 = latest[min(latest)]["median_wall_s"]
    rows = []
    for p in sorted(latest):
        r = latest[p]
        s = t1 / max(r["median_wall_s"], 1e-9)
        rows.append({
            "ranks": p,
            "live_urls": r["live_urls"],
            "inaccessible_urls": r["inaccessible_urls"],
            "median_wall_s": round(r["median_wall_s"], 6),
            "median_remote_io_s": round(r["median_remote_io_s"], 6),
            "speedup": round(s, 3),
            "efficiency_pct": round(s / p * 100, 1),
            "per_rank_items": ";".join(map(str, r["per_rank_items"])),
            "per_rank_remote_io_s": ";".join(f"{x:.4f}" for x in r["per_rank_remote_io_s"]),
            "backend": r["backend"],
            "note": "LIVE (public licensed images) I/O-bound remote URL fetch & fingerprint in RAM",
        })
    with LIVE_CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {LIVE_CSV_OUT}")
    return rows


def driver(ranks: list[int], repeat: int, trials: int, live_query: str = "", offline: bool = False) -> None:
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

    if live_query.strip() and not offline:
        from deepguard.sources.live_openverse import discover_openverse_candidates

        print(f"\nDiscovering LIVE Openverse URLs for query='{live_query.strip()}'...")
        disc = discover_openverse_candidates(live_query.strip(), page_size=20)
        if disc["status"] != "ok" or not disc["candidates"]:
            print(
                f"[LIVE-URL BENCH SKIPPED] Network/Openverse unavailable ({disc.get('reason', '0 results')}). "
                "Offline benchmark succeeded cleanly."
            )
            return
        RESULTS.mkdir(exist_ok=True)
        LIVE_RAW.unlink(missing_ok=True)
        LIVE_URLS_CACHE.write_text(json.dumps(disc["candidates"], indent=2), encoding="utf-8")
        try:
            for p in ranks:
                if launcher is None:
                    if p == 1:
                        live_worker(trials, LIVE_URLS_CACHE)
                    continue
                cmd = [launcher]
                if Path(launcher).stem.lower() == "mpirun":
                    cmd += ["--allow-run-as-root", "--oversubscribe"]
                cmd += [
                    "-np",
                    str(p),
                    sys.executable,
                    __file__,
                    "--live-worker",
                    "--trials",
                    str(trials),
                ]
                subprocess.run(cmd, check=False, cwd=ROOT)
            aggregate_live()
        finally:
            LIVE_URLS_CACHE.unlink(missing_ok=True)
    elif live_query.strip() and offline:
        print("[LIVE-URL BENCH SKIPPED] --offline mode enabled.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=1, help="multiply candidate list (labelled in output)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--ranks", default="1,2,4")
    ap.add_argument("--live-openverse", default="", help="Optional keyword query for I/O-bound live URL MPI bench")
    ap.add_argument("--offline", action="store_true", help="Disable optional live-URL benchmark mode")
    ap.add_argument("--live-worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.live_worker:
        raise SystemExit(live_worker(a.trials, LIVE_URLS_CACHE))
    if a.aggregate:
        aggregate()
    elif a.driver:
        driver(
            [int(x) for x in a.ranks.split(",")],
            a.repeat,
            a.trials,
            live_query=a.live_openverse,
            offline=a.offline,
        )
    else:
        worker(a.repeat, a.trials)
