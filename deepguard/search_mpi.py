"""Distributed near-duplicate search over the SIMULATED corpora with mpi4py.

Rank 0 Bcasts the query fingerprint (SHA-256 + 64-bit pHash), Scatterv splits
the candidate file list across ranks, every rank computes SHA-256 / pHash /
similarity = 100 * (1 - Hamming/64), Gatherv returns the results to rank 0 and
rank 0 deduplicates. Timed with MPI_Wtime (including result collection).

If mpi4py is not installed the *same* code path runs with a single-process
communicator. Run under MPI with e.g.:

    mpirun --allow-run-as-root --oversubscribe -np 4 python -m deepguard.search_mpi --json-out out.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from deepguard.corpora import CATEGORIES, CORPORA_DIR

THRESHOLD = 60.0
THRESHOLD_NOTE = "60% is a project rule, not an identity match"
_ROW_COLS = 5  # hamming, similarity, exact, status(0 ok / 1 inaccessible), rank


class ScanSelectionError(ValueError):
    """Raised when a custom scan selection is empty or invalid."""


# ---------------------------------------------------------------- fingerprints
def fingerprint_bytes(raw: bytes) -> dict:
    from deepguard.vault import compute_phash64

    return {"sha256": hashlib.sha256(raw).hexdigest(), "phash64": compute_phash64(raw)}


def similarity(phash_a: str, phash_b: str) -> tuple[int, float]:
    ham = bin(int(phash_a, 16) ^ int(phash_b, 16)).count("1")
    return ham, 100.0 * (1.0 - ham / 64.0)


# ---------------------------------------------------------------- sources/scope
def load_sources(corpora_dir: Path | str = CORPORA_DIR) -> list[dict]:
    """Return every source file listed in the 4 category metadata.json files."""
    corpora_dir = Path(corpora_dir)
    sources = []
    for cat in CATEGORIES:
        meta_path = corpora_dir / cat / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for item in meta.get("items", []):
            ref_type = "url" if "url" in item else "dataset_id"
            sources.append({
                "rel": f"{cat}/{item['file']}",
                "source_category": cat,
                "ref_type": ref_type,
                "source_ref": item.get(ref_type, ""),
                "collected_at": item.get("collected_at", ""),
                "simulated": bool(item.get("simulated", True)),
            })
    return sources


def select_candidates(
    sources: list[dict], mode: str = "general",
    categories: list[str] | None = None, files: list[str] | None = None,
) -> list[dict]:
    """General = all 4 categories. Custom = union of ticked categories / individual files."""
    if mode == "general":
        return list(sources)
    if mode != "custom":
        raise ScanSelectionError(f"Unknown scan mode '{mode}'.")
    categories, files = list(categories or []), list(files or [])
    if not categories and not files:
        raise ScanSelectionError("Custom scan: select at least one category or source.")
    bad_cats = [c for c in categories if c not in CATEGORIES]
    known = {s["rel"] for s in sources}
    bad_files = [f for f in files if f not in known]
    if bad_cats or bad_files:
        raise ScanSelectionError(f"Unknown selection: {bad_cats + bad_files}")
    chosen = [s for s in sources if s["source_category"] in categories or s["rel"] in files]
    if not chosen:
        raise ScanSelectionError("Custom scan: selection contains no source files.")
    return chosen


# ---------------------------------------------------------------- communicator
class _SerialComm:
    """Single-process stand-in implementing the subset of the MPI API we use."""

    def Get_rank(self) -> int:
        return 0

    def Get_size(self) -> int:
        return 1

    def Barrier(self) -> None:
        return None

    def bcast(self, obj, root=0):
        return obj

    def Bcast(self, buf, root=0) -> None:
        return None

    def gather(self, obj, root=0):
        return [obj]

    def Scatterv(self, sendspec, recvbuf, root=0) -> None:
        recvbuf[...] = sendspec[0][: recvbuf.size]

    def Gatherv(self, sendbuf, recvspec, root=0) -> None:
        recvspec[0][: sendbuf.size] = sendbuf


def get_comm():
    """Return (comm, wtime, backend_label, mpi_types). Lazy-imports mpi4py."""
    try:
        from mpi4py import MPI  # type: ignore[import-not-found]

        comm = MPI.COMM_WORLD
        types = {"u8": MPI.UINT8_T, "u64": MPI.UINT64_T, "f64": MPI.DOUBLE}
        return comm, MPI.Wtime, f"mpi4py ({comm.Get_size()} rank(s))", types
    except Exception:
        return _SerialComm(), time.perf_counter, "single process (mpi4py not installed)", {}


def _split(n: int, size: int) -> list[int]:
    base, rem = divmod(n, size)
    return [base + (1 if r < rem else 0) for r in range(size)]


def _displs(counts: list[int]) -> list[int]:
    out, acc = [], 0
    for c in counts:
        out.append(acc)
        acc += c
    return out


def _spec(buf, counts, types, key):
    if buf is None:  # non-root ranks: send/recv buffer is ignored by MPI
        return None
    return [buf, counts, _displs(counts), types[key]] if types else [buf, counts, _displs(counts), None]


# ---------------------------------------------------------------- core search
def run_search(
    query_fp: dict | None,
    candidates: list[dict] | None,
    corpora_dir: Path | str = CORPORA_DIR,
    inaccessible: list[str] | None = None,
    threshold: float = THRESHOLD,
    repeat: int = 1,
    progress=None,
    comm_bundle=None,
) -> dict | None:
    """Collective search. All ranks must call it; only rank 0 returns the result dict."""
    import numpy as np

    comm, wtime, backend, types = comm_bundle or get_comm()
    rank, size = comm.Get_rank(), comm.Get_size()

    # ---- rank 0 prepares the work list (outside the timed region)
    blocked: list[dict] = []
    work: list[dict] = []
    if rank == 0:
        marks = set(inaccessible or [])
        for c in candidates:
            if c["source_category"] in marks or c["rel"] in marks:
                blocked.append(c)
            else:
                work.append(c)
        work = work * max(1, int(repeat))
        encoded = [c["rel"].encode("utf-8") for c in work]
        width = max([len(e) for e in encoded] + [1])
        cfg = {"width": width, "n": len(work), "corpora": str(Path(corpora_dir).resolve())}
    else:
        cfg = None

    comm.Barrier()
    t0 = wtime()
    cfg = comm.bcast(cfg, root=0)
    width, n_total, root_dir = cfg["width"], cfg["n"], Path(cfg["corpora"])

    # ---- Bcast query fingerprint: 32 SHA-256 bytes + 8 pHash bytes
    qbuf = np.zeros(40, dtype=np.uint8)
    if rank == 0:
        qbuf[:32] = np.frombuffer(bytes.fromhex(query_fp["sha256"]), dtype=np.uint8)
        qbuf[32:] = np.frombuffer(int(query_fp["phash64"], 16).to_bytes(8, "big"), dtype=np.uint8)
    comm.Bcast(qbuf, root=0)
    q_sha = bytes(qbuf[:32]).hex()
    q_phash = f"{int.from_bytes(bytes(qbuf[32:]), 'big'):016x}"

    # ---- Scatterv the candidate paths (fixed-width byte rows)
    counts = _split(n_total, size)
    send = None
    if rank == 0:
        send = np.zeros((max(n_total, 1), width), dtype=np.uint8)
        for i, e in enumerate(encoded):
            send[i, : len(e)] = np.frombuffer(e, dtype=np.uint8)
        send = send.reshape(-1)
    my_n = counts[rank]
    recv = np.zeros(my_n * width, dtype=np.uint8)
    comm.Scatterv(_spec(send, [c * width for c in counts], types, "u8"), recv, root=0)

    # ---- local work
    t_local = wtime()
    rows = np.zeros((my_n, _ROW_COLS), dtype=np.float64)
    shas = np.zeros((my_n, 32), dtype=np.uint8)
    phs = np.zeros(my_n, dtype=np.uint64)
    from deepguard.vault import compute_phash64

    for i in range(my_n):
        rel = bytes(recv[i * width:(i + 1) * width]).rstrip(b"\x00").decode("utf-8")
        try:
            raw = (root_dir / rel).read_bytes()
            sha = hashlib.sha256(raw).digest()
            ph = compute_phash64(raw)
            ham, sim = similarity(q_phash, ph)
            rows[i] = (ham, sim, 1.0 if sha.hex() == q_sha else 0.0, 0.0, rank)
            shas[i] = np.frombuffer(sha, dtype=np.uint8)
            phs[i] = int(ph, 16)
        except Exception:
            rows[i] = (-1, 0.0, 0.0, 1.0, rank)
        if progress is not None:
            progress(i + 1, my_n)
    local_s = wtime() - t_local

    # ---- Gatherv results to rank 0
    g_rows = np.zeros(max(n_total, 1) * _ROW_COLS, dtype=np.float64) if rank == 0 else None
    g_shas = np.zeros(max(n_total, 1) * 32, dtype=np.uint8) if rank == 0 else None
    g_phs = np.zeros(max(n_total, 1), dtype=np.uint64) if rank == 0 else None
    comm.Gatherv(rows.reshape(-1), _spec(g_rows, [c * _ROW_COLS for c in counts], types, "f64"), root=0)
    comm.Gatherv(shas.reshape(-1), _spec(g_shas, [c * 32 for c in counts], types, "u8"), root=0)
    comm.Gatherv(phs, _spec(g_phs, counts, types, "u64"), root=0)
    per_rank = comm.gather({"rank": rank, "items": my_n, "compute_s": round(local_s, 6)}, root=0)

    if rank != 0:
        return None

    # ---- rank 0: decode + deduplicate (repeat / duplicate listings)
    g_rows = g_rows[: n_total * _ROW_COLS].reshape(n_total, _ROW_COLS)
    g_shas = g_shas[: n_total * 32].reshape(n_total, 32)
    now = datetime.now(timezone.utc).isoformat()
    seen: dict[str, dict] = {}
    for i, c in enumerate(work):
        if c["rel"] in seen:
            continue
        ham, sim, exact, status, wrank = (float(v) for v in g_rows[i])
        rec = dict(c)
        if status == 1.0:
            rec.update(status="inaccessible", reason="read error on worker", sha256=None,
                       phash64=None, hamming=None, similarity=None, exact_sha256=False, qualifies=False)
        else:
            exact_b = bool(exact)
            qual = exact_b or sim >= threshold
            rec.update(status="match" if qual else "no_match", reason="",
                       sha256=bytes(g_shas[i]).hex(), phash64=f"{int(g_phs[i]):016x}",
                       hamming=int(ham), similarity=round(float(sim), 2),
                       exact_sha256=exact_b, qualifies=qual)
        rec.update(rank=int(wrank), scanned_at_utc=now)
        seen[c["rel"]] = rec
    wall = wtime() - t0  # includes Bcast, Scatterv, compute, Gatherv and dedup

    for c in blocked:
        seen[c["rel"]] = dict(c, status="inaccessible", reason="source marked inaccessible (demo)",
                              sha256=None, phash64=None, hamming=None, similarity=None,
                              exact_sha256=False, qualifies=False, rank=None, scanned_at_utc=now)
    results = sorted(seen.values(), key=lambda r: (-(r["similarity"] or -1), r["rel"]))
    return {
        "backend": backend,
        "ranks": size,
        "query": {"sha256": q_sha, "phash64": q_phash},
        "threshold": threshold,
        "threshold_note": THRESHOLD_NOTE,
        "repeat": int(repeat),
        "items_processed": n_total,
        "duplicates_removed": n_total - (len(seen) - len(blocked)),
        "wall_time_s": round(wall, 6),
        "per_rank": per_rank,
        "results": results,
        "summary": summarize(results),
    }


def summarize(results: list[dict]) -> dict:
    by_cat: dict[str, dict] = {}
    for r in results:
        s = by_cat.setdefault(r["source_category"], {"selected": 0, "match": 0, "no_match": 0, "inaccessible": 0})
        s["selected"] += 1
        s[r["status"]] += 1
    total = {k: sum(v[k] for v in by_cat.values()) for k in ("selected", "match", "no_match", "inaccessible")}
    return {"by_category": by_cat, "total": total}


def evaluate(result: dict, corpora_dir: Path | str = CORPORA_DIR) -> dict | None:
    """FP/FN against ground_truth.json, if the query is one of the seeded queries."""
    gt_path = Path(corpora_dir) / "ground_truth.json"
    if not gt_path.exists():
        return None
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    qkey = next((k for k, q in gt["queries"].items() if q["sha256"] == result["query"]["sha256"]), None)
    if qkey is None:
        return None
    tp, fp, fn, tn, fp_files, fn_files, missed_inacc = 0, 0, 0, 0, [], [], []
    for r in result["results"]:
        truth = gt["files"].get(r["rel"], {}).get("match", {}).get(qkey, False)
        if r["status"] == "inaccessible":
            if truth:
                missed_inacc.append(r["rel"])
            continue
        pred = r["qualifies"]
        if pred and truth:
            tp += 1
        elif pred:
            fp += 1
            fp_files.append(r["rel"])
        elif truth:
            fn += 1
            fn_files.append(r["rel"])
        else:
            tn += 1
    return {"query_key": qkey, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "false_positives": fp_files, "false_negatives": fn_files,
            "true_matches_in_inaccessible_sources": missed_inacc}


# ---------------------------------------------------------------- CLI
def _csv(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--corpora", default=str(CORPORA_DIR))
    p.add_argument("--query", default=None, help="query image path (default: seeded query.png)")
    p.add_argument("--query-sha", default=None)
    p.add_argument("--query-phash", default=None)
    p.add_argument("--mode", choices=["general", "custom"], default="general")
    p.add_argument("--categories", default="")
    p.add_argument("--files", default="")
    p.add_argument("--inaccessible", default="")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--json-out", default=None)
    a = p.parse_args(argv)

    bundle = get_comm()
    rank = bundle[0].Get_rank()
    qfp, cands, err = None, None, None
    if rank == 0:
        try:
            if a.query_sha and a.query_phash:
                qfp = {"sha256": a.query_sha, "phash64": a.query_phash}
            else:
                qpath = Path(a.query) if a.query else Path(a.corpora) / "query" / "query.png"
                qfp = fingerprint_bytes(qpath.read_bytes())
            cands = select_candidates(load_sources(a.corpora), a.mode, _csv(a.categories), _csv(a.files))
        except (ScanSelectionError, OSError) as exc:
            err = str(exc)
    err = bundle[0].bcast(err, root=0)
    if err:
        if rank == 0:
            print(f"ERROR: {err}", file=sys.stderr)
        return 2
    res = run_search(qfp, cands, a.corpora, _csv(a.inaccessible), a.threshold, a.repeat, comm_bundle=bundle)
    if rank == 0:
        res["evaluation"] = evaluate(res, a.corpora)
        if a.json_out:
            Path(a.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        t = res["summary"]["total"]
        print(f"[{res['backend']}] {t} wall={res['wall_time_s']:.4f}s repeat={res['repeat']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
