"""Distributed near-duplicate search over SIMULATED corpora & live/onion URLs with mpi4py.

Rank 0 Bcasts the query fingerprint (SHA-256 + 64-bit pHash), Scatterv partitions
both local corpus paths and remote candidate URLs across ranks, each rank either
reads local corpus bytes (CPU-bound) or fetches remote thumbnails/images in memory
(I/O-bound, timed separately per rank), computes SHA-256 / pHash /
similarity = 100 * (1 - Hamming/64), Gatherv returns results to rank 0, and rank 0
deduplicates. Timed end-to-end with MPI_Wtime (including result collection).

If mpi4py is not installed, the *same* collective code path runs with a
single-process communicator.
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
    """Return every local SIMULATED source file listed in the 4 category metadata.json files."""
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
                "source_label": "SIMULATED",
                "ref_type": ref_type,
                "source_ref": item.get(ref_type, ""),
                "collected_at": item.get("collected_at", ""),
                "simulated": bool(item.get("simulated", True)),
                "is_remote": False,
                "fetch_kind": "local",
            })
    return sources


def select_candidates(
    sources: list[dict],
    mode: str = "general",
    categories: list[str] | None = None,
    files: list[str] | None = None,
    extra_candidates: list[dict] | None = None,
) -> list[dict]:
    """General = all 4 SIMULATED categories (+ optional live candidates). Custom = ticked scope."""
    extras = list(extra_candidates or [])
    if mode == "general":
        return list(sources) + extras
    if mode != "custom":
        raise ScanSelectionError(f"Unknown scan mode '{mode}'.")
    categories, files = list(categories or []), list(files or [])
    if not categories and not files and not extras:
        raise ScanSelectionError("Custom scan: select at least one category, individual source, or live/onion source.")
    bad_cats = [c for c in categories if c not in CATEGORIES]
    known = {s["rel"] for s in sources}
    bad_files = [f for f in files if f not in known]
    if bad_cats or bad_files:
        raise ScanSelectionError(f"Unknown selection: {bad_cats + bad_files}")
    chosen = [s for s in sources if s["source_category"] in categories or s["rel"] in files] + extras
    if not chosen:
        raise ScanSelectionError("Custom scan: selection contains no source files or URLs.")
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
    if buf is None:
        return None
    return [buf, counts, _displs(counts), types[key]] if types else [buf, counts, _displs(counts), None]


def _fetch_remote_task(task: dict) -> dict:
    """Worker-side dispatcher for remote candidate URLs (in-memory only, no disk writes)."""
    kind = task.get("k", "")
    url = task.get("u", "")
    if kind == "openverse":
        from deepguard.sources.live_openverse import fetch_openverse_thumbnail_in_memory

        return fetch_openverse_thumbnail_in_memory(url)
    if kind == "wikimedia":
        from deepguard.sources.live_wikimedia import fetch_wikimedia_thumbnail_in_memory

        return fetch_wikimedia_thumbnail_in_memory(url)
    if kind == "reverse_image":
        from deepguard.sources.reverse_image import fetch_reverse_candidate_in_memory

        return fetch_reverse_candidate_in_memory(url, allowed_host=task.get("h") or None)
    if kind == "authorized_url":
        from deepguard.sources.authorized_url import fetch_authorized_image_in_memory

        return fetch_authorized_image_in_memory(url, allowed_host=task.get("h") or None)
    if kind == "tor_onion":
        from crawler.tor_source import fetch_onion_image_in_memory

        return fetch_onion_image_in_memory(
            url,
            allowlist_path=task.get("a") or None,
            fallback_base_url=task.get("fb") or None,
        )
    return {"ok": False, "reason": f"Unsupported remote fetch kind '{kind}'"}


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
    remote_fetcher=None,
) -> dict | None:
    """Collective search across local files and/or remote URLs. Only rank 0 returns dict."""
    import numpy as np

    comm, wtime, backend, types = comm_bundle or get_comm()
    rank, size = comm.Get_rank(), comm.Get_size()
    fetcher = remote_fetcher or _fetch_remote_task

    blocked: list[tuple[dict, str]] = []
    work: list[dict] = []
    encoded: list[bytes] = []
    if rank == 0:
        marks = set(inaccessible or [])
        for c in candidates or []:
            if c.get("fetch_kind") == "inaccessible_precheck":
                blocked.append((c, str(c.get("precheck_reason") or "source unreachable")))
            elif c["source_category"] in marks or c["rel"] in marks:
                blocked.append((c, "source marked inaccessible (demo)"))
            else:
                work.append(c)
        work = work * max(1, int(repeat))
        for c in work:
            kind = c.get("fetch_kind") or ("remote" if c.get("is_remote") else "local")
            payload = {
                "k": kind,
                "r": c["rel"],
                "u": c.get("fetch_url", ""),
                "h": c.get("allowed_host", ""),
                "a": c.get("allowlist_path", ""),
                "fb": c.get("fallback_base_url", ""),
            }
            encoded.append(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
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

    # ---- Scatterv candidate descriptors (local paths + remote URLs) across ranks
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

    # ---- Worker execution: separate CPU local-file timing from I/O-bound remote URL timing
    rows = np.zeros((my_n, _ROW_COLS), dtype=np.float64)
    shas = np.zeros((my_n, 32), dtype=np.uint8)
    phs = np.zeros(my_n, dtype=np.uint64)
    worker_aux: dict[int, dict] = {}

    local_compute_s = 0.0
    remote_io_s = 0.0
    local_items = 0
    remote_items = 0

    from deepguard.vault import compute_phash64

    for i in range(my_n):
        raw_desc = bytes(recv[i * width:(i + 1) * width]).rstrip(b"\x00").decode("utf-8")
        task = json.loads(raw_desc)
        kind = task.get("k", "local")

        if kind == "local":
            t_item = wtime()
            local_items += 1
            try:
                raw = (root_dir / task["r"]).read_bytes()
                sha = hashlib.sha256(raw).digest()
                ph = compute_phash64(raw)
                ham, sim = similarity(q_phash, ph)
                rows[i] = (ham, sim, 1.0 if sha.hex() == q_sha else 0.0, 0.0, rank)
                shas[i] = np.frombuffer(sha, dtype=np.uint8)
                phs[i] = int(ph, 16)
            except Exception as exc:
                rows[i] = (-1, 0.0, 0.0, 1.0, rank)
                worker_aux[i] = {"reason": f"read error on worker: {exc}"}
            local_compute_s += wtime() - t_item
        else:
            t_item = wtime()
            remote_items += 1
            out = fetcher(task)
            if out.get("ok"):
                sha_hex = out["sha256"]
                ph = out["phash64"]
                ham, sim = similarity(q_phash, ph)
                exact = 1.0 if sha_hex == q_sha else 0.0
                rows[i] = (ham, sim, exact, 0.0, rank)
                shas[i] = np.frombuffer(bytes.fromhex(sha_hex), dtype=np.uint8)
                phs[i] = int(ph, 16)
                aux_entry: dict = {}
                if out.get("thumbnail_b64_jpeg"):
                    aux_entry["thumbnail_b64_jpeg"] = out["thumbnail_b64_jpeg"]
                if out.get("transport_note"):
                    aux_entry["transport_note"] = out["transport_note"]
                if aux_entry:
                    worker_aux[i] = aux_entry
            else:
                rows[i] = (-1, 0.0, 0.0, 1.0, rank)
                worker_aux[i] = {"reason": out.get("reason") or "remote URL unreachable"}
            remote_io_s += wtime() - t_item

        if progress is not None:
            progress(i + 1, my_n)

    # ---- Gatherv results to rank 0
    g_rows = np.zeros(max(n_total, 1) * _ROW_COLS, dtype=np.float64) if rank == 0 else None
    g_shas = np.zeros(max(n_total, 1) * 32, dtype=np.uint8) if rank == 0 else None
    g_phs = np.zeros(max(n_total, 1), dtype=np.uint64) if rank == 0 else None
    comm.Gatherv(rows.reshape(-1), _spec(g_rows, [c * _ROW_COLS for c in counts], types, "f64"), root=0)
    comm.Gatherv(shas.reshape(-1), _spec(g_shas, [c * 32 for c in counts], types, "u8"), root=0)
    comm.Gatherv(phs, _spec(g_phs, counts, types, "u64"), root=0)

    per_rank = comm.gather(
        {
            "rank": rank,
            "items": my_n,
            "local_items": local_items,
            "remote_url_items": remote_items,
            "compute_s": round(local_compute_s, 6),
            "remote_io_s": round(remote_io_s, 6),
        },
        root=0,
    )
    gathered_aux = comm.gather(worker_aux, root=0)

    if rank != 0:
        return None

    # ---- Flatten worker_aux indices back to global work indices
    global_aux: dict[int, dict] = {}
    displs = _displs(counts)
    for r_idx, aux_map in enumerate(gathered_aux or []):
        base = displs[r_idx]
        for local_i, val in (aux_map or {}).items():
            global_aux[base + int(local_i)] = val

    # ---- rank 0: decode + deduplicate
    g_rows = g_rows[: n_total * _ROW_COLS].reshape(n_total, _ROW_COLS)
    g_shas = g_shas[: n_total * 32].reshape(n_total, 32)
    now = datetime.now(timezone.utc).isoformat()
    seen: dict[str, dict] = {}
    for i, c in enumerate(work):
        if c["rel"] in seen:
            continue
        ham, sim, exact, status, wrank = (float(v) for v in g_rows[i])
        aux = global_aux.get(i, {})
        rec = dict(c)
        rec.setdefault("source_label", "SIMULATED" if c.get("simulated", True) else "LIVE")
        if status == 1.0:
            rec.update(
                status="inaccessible",
                reason=aux.get("reason") or "read/fetch error on worker",
                sha256=None,
                phash64=None,
                hamming=None,
                similarity=None,
                exact_sha256=False,
                qualifies=False,
            )
        else:
            exact_b = bool(exact)
            qual = exact_b or sim >= threshold
            rec.update(
                status="match" if qual else "no_match",
                reason=aux.get("transport_note", ""),
                sha256=bytes(g_shas[i]).hex(),
                phash64=f"{int(g_phs[i]):016x}",
                hamming=int(ham),
                similarity=round(float(sim), 2),
                exact_sha256=exact_b,
                qualifies=qual,
            )
            if aux.get("thumbnail_b64_jpeg"):
                rec["thumbnail_b64_jpeg"] = aux["thumbnail_b64_jpeg"]
        rec.update(rank=int(wrank), scanned_at_utc=now)
        seen[c["rel"]] = rec
    wall = wtime() - t0  # includes Bcast, Scatterv, local/IO work, Gatherv and dedup

    for c, reason in blocked:
        rec = dict(c)
        rec.setdefault("source_label", "SIMULATED" if c.get("simulated", True) else "LIVE")
        rec.update(
            status="inaccessible",
            reason=reason,
            sha256=None,
            phash64=None,
            hamming=None,
            similarity=None,
            exact_sha256=False,
            qualifies=False,
            rank=None,
            scanned_at_utc=now,
        )
        seen[c["rel"]] = rec

    results = sorted(seen.values(), key=lambda r: (-(r["similarity"] or -1), r["rel"]))
    max_local_s = max((p["compute_s"] for p in per_rank), default=0.0)
    max_io_s = max((p["remote_io_s"] for p in per_rank), default=0.0)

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
        "timing": {
            "wall_time_s": round(wall, 6),
            "max_local_compute_s": round(max_local_s, 6),
            "max_remote_io_s": round(max_io_s, 6),
            "local_items_processed": sum(p["local_items"] for p in per_rank),
            "remote_url_items_processed": sum(p["remote_url_items"] for p in per_rank),
        },
        "per_rank": per_rank,
        "results": results,
        "summary": summarize(results),
    }


def summarize(results: list[dict]) -> dict:
    by_cat: dict[str, dict] = {}
    for r in results:
        cat = r["source_category"]
        s = by_cat.setdefault(
            cat,
            {
                "source_label": r.get("source_label", "SIMULATED"),
                "selected": 0,
                "match": 0,
                "no_match": 0,
                "inaccessible": 0,
            },
        )
        s["selected"] += 1
        s[r["status"]] += 1
    total = {k: sum(v[k] for v in by_cat.values()) for k in ("selected", "match", "no_match", "inaccessible")}
    return {"by_category": by_cat, "total": total}


def evaluate(result: dict, corpora_dir: Path | str = CORPORA_DIR) -> dict | None:
    """FP/FN against ground_truth.json (evaluated over SIMULATED corpus items)."""
    gt_path = Path(corpora_dir) / "ground_truth.json"
    if not gt_path.exists():
        return None
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    qkey = next((k for k, q in gt["queries"].items() if q["sha256"] == result["query"]["sha256"]), None)
    if qkey is None:
        return None
    tp, fp, fn, tn, fp_files, fn_files, missed_inacc = 0, 0, 0, 0, [], [], []
    for r in result["results"]:
        if r["rel"] not in gt["files"]:
            continue  # external live/onion source has no synthetic ground-truth label
        truth = gt["files"][r["rel"]].get("match", {}).get(qkey, False)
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
    return {
        "query_key": qkey,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "false_positives": fp_files,
        "false_negatives": fn_files,
        "true_matches_in_inaccessible_sources": missed_inacc,
    }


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
    p.add_argument("--extra-candidates-json", default=None, help="JSON file of discovered remote/onion candidate URLs")
    p.add_argument("--openverse-query", default="", help="Optional Openverse keyword query discovered on rank 0")
    p.add_argument("--openverse-page-size", type=int, default=12)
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

            extras: list[dict] = []
            if a.extra_candidates_json:
                extras.extend(json.loads(Path(a.extra_candidates_json).read_text(encoding="utf-8")))
            if a.openverse_query.strip():
                from deepguard.sources.live_openverse import OPENVERSE_LABEL, discover_openverse_candidates

                disc = discover_openverse_candidates(a.openverse_query.strip(), page_size=a.openverse_page_size)
                if disc["status"] == "ok":
                    extras.extend(disc["candidates"])
                else:
                    extras.append({
                        "rel": "live_openverse/discovery_inaccessible",
                        "source_category": "live_openverse",
                        "source_label": OPENVERSE_LABEL,
                        "simulated": False,
                        "is_remote": True,
                        "fetch_kind": "inaccessible_precheck",
                        "ref_type": "url",
                        "source_ref": "https://api.openverse.org/v1/images/",
                        "precheck_reason": disc["reason"],
                    })

            cands = select_candidates(
                load_sources(a.corpora),
                a.mode,
                _csv(a.categories),
                _csv(a.files),
                extra_candidates=extras,
            )
        except (ScanSelectionError, OSError, ValueError) as exc:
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
        tm = res["timing"]
        print(
            f"[{res['backend']}] {t} wall={res['wall_time_s']:.4f}s "
            f"(local={tm['max_local_compute_s']:.4f}s, remote_io={tm['max_remote_io_s']:.4f}s) "
            f"repeat={res['repeat']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
