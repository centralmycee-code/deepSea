"""Page 3: Seed SIMULATED demo data and run the MPI near-duplicate search."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from deepguard.audit import append_event
from deepguard.auth import render_auth_gate
from deepguard.corpora import CATEGORIES, CORPORA_DIR
from deepguard.db import init_db
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — Scan", page_icon="🔎", layout="wide")
ROOT = Path(__file__).resolve().parent.parent
QUERY_OPTIONS = ("Seeded query A (SIMULATED)", "Seeded no-match query B (SIMULATED)", "One of my vault images")


def render_seed_section() -> None:
    st.subheader("Demo data (SIMULATED)")
    st.caption("All corpora are SIMULATED: synthetic Pillow images, no real people, no real URLs.")
    if st.button("Seed demo data"):
        from deepguard.seeder import seed_demo

        rows = seed_demo()
        st.success(f"Seeded {len(rows)} SIMULATED files (deterministic; reseeding gives identical files).")
        st.dataframe(rows, width="stretch", hide_index=True)


def mpi_launcher() -> str | None:
    if importlib.util.find_spec("mpi4py") is None:
        return None
    return shutil.which("mpiexec") or shutil.which("mpirun")


def run_via_subprocess(launcher: str, n: int, args: list[str]) -> dict:
    out = Path(tempfile.mkdtemp()) / "scan.json"
    cmd = [launcher]
    if Path(launcher).stem.lower() == "mpirun":
        cmd.append("--oversubscribe")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
    cmd += ["-n", str(n), sys.executable, "-m", "deepguard.search_mpi", *args, "--json-out", str(out)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"MPI run failed ({proc.returncode}): {proc.stderr[-800:]}")
    res = json.loads(out.read_text(encoding="utf-8"))
    res["execution"] = f"subprocess: {' '.join(cmd[:cmd.index(sys.executable)])} (MPI, {n} ranks)"
    return res


def get_query(user: dict) -> tuple[dict | None, str, bytes | None]:
    from deepguard.search_mpi import fingerprint_bytes

    choice = st.radio("Query image", QUERY_OPTIONS, horizontal=True)
    if choice == QUERY_OPTIONS[2]:
        from deepguard.vault import get_vault_image_bytes, list_vault_images

        items = list_vault_images(user["id"])
        if not items:
            st.warning("Your vault is empty. Upload an image on the Vault page first.")
            return None, "vault", None
        labels = {f"{i['filename']} ({i['image_id'][:8]})": i["image_id"] for i in items}
        image_id = labels[st.selectbox("Vault image", list(labels))]
        raw = get_vault_image_bytes(user["id"], image_id)  # decrypted in memory only
        return (fingerprint_bytes(raw) if raw else None), f"vault:{image_id}", raw
    rel = "query/query.png" if choice == QUERY_OPTIONS[0] else "query/query_nomatch.png"
    path = CORPORA_DIR / rel
    if not path.exists():
        st.warning("Seeded queries not found. Click **Seed demo data** first.")
        return None, rel, None
    raw = path.read_bytes()
    return fingerprint_bytes(raw), rel, raw


def render_result(res: dict) -> None:
    st.subheader("Results")
    st.info(f"Executed via **{res['execution']}** — backend: `{res['backend']}`")
    st.warning(f"⚠️ {res['threshold_note']}. Qualifies if SHA-256 matches exactly OR similarity ≥ "
               f"{res['threshold']:.0f}%.")
    c1, c2, c3, c4 = st.columns(4)
    t = res["summary"]["total"]
    c1.metric("Wall time (MPI_Wtime, incl. gather)", f"{res['wall_time_s']:.4f} s")
    c2.metric("Matches", t["match"])
    c3.metric("No match", t["no_match"])
    c4.metric("Inaccessible", t["inaccessible"])

    st.write("**Per-source status** (SIMULATED sources)")
    st.dataframe([{"source_category": k, **v} for k, v in res["summary"]["by_category"].items()],
                 width="stretch", hide_index=True)
    st.write("**Per-rank work**")
    st.dataframe(res["per_rank"], width="stretch", hide_index=True)

    ev = res.get("evaluation")
    st.write("**Accuracy vs ground_truth.json**")
    if ev is None:
        st.caption("No ground truth for this query (not a seeded query): FP/FN not computable.")
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("True positives", ev["tp"])
        e2.metric("False positives", ev["fp"])
        e3.metric("False negatives", ev["fn"])
        e4.metric("True negatives", ev["tn"])
        if ev["false_positives"]:
            st.write(f"False positives: `{', '.join(ev['false_positives'])}`")
        if ev["false_negatives"]:
            st.write(f"False negatives: `{', '.join(ev['false_negatives'])}`")
        if ev["true_matches_in_inaccessible_sources"]:
            st.write("True matches not scanned (inaccessible): "
                     f"`{', '.join(ev['true_matches_in_inaccessible_sources'])}`")

    cols = ["status", "similarity", "exact_sha256", "source_category", "ref_type", "source_ref",
            "rel", "collected_at", "scanned_at_utc", "rank", "hamming", "phash64", "sha256", "reason"]
    st.write("**All candidates** (SIMULATED)")
    st.dataframe([{k: r.get(k) for k in cols} for r in res["results"]], width="stretch", hide_index=True)


def render_scan_section(user: dict) -> None:
    from deepguard.search_mpi import ScanSelectionError, evaluate, load_sources, run_search, select_candidates

    st.subheader("Near-duplicate scan")
    sources = load_sources()
    if not sources:
        st.info("No corpora found. Click **Seed demo data** first.")
        return

    query_fp, query_label, raw = get_query(user)
    if raw:
        st.image(raw, caption=f"Query: {query_label}", width=160)

    mode = st.radio("Scan type", ("General Scan (all 4 categories)", "Custom Scan"), horizontal=True)
    cats, files = [], []
    if mode.startswith("Custom"):
        cats = st.multiselect("Categories", CATEGORIES)
        by_rel = {f"{s['rel']} — {s['source_ref']}": s["rel"] for s in sources}
        files = [by_rel[x] for x in st.multiselect("Individual sources", list(by_rel))]

    inacc_opts = ["(none)", *CATEGORIES, *[s["rel"] for s in sources]]
    inacc = st.selectbox("Mark one source inaccessible (demo)", inacc_opts)
    inaccessible = [] if inacc == "(none)" else [inacc]

    launcher = mpi_launcher()
    if launcher:
        n_ranks = st.number_input("MPI ranks", 1, 8, 2)
        st.caption(f"MPI launcher found: `{launcher}` — scan runs as a subprocess.")
    else:
        n_ranks = 1
        st.caption("mpiexec/mpirun + mpi4py not available: scan runs **1 rank in-process** "
                   "(same code path, single-process communicator).")

    try:
        selected = select_candidates(sources, "general" if mode.startswith("General") else "custom", cats, files)
    except ScanSelectionError as exc:
        st.error(str(exc))
        return
    sel_cats = sorted({s["source_category"] for s in selected})
    st.write(f"**Selected sources:** {len(selected)} files in {', '.join(sel_cats)} (all SIMULATED)")
    if inaccessible:
        st.write(f"**Unavailable (demo):** `{inaccessible[0]}`")

    if st.button("Run scan", type="primary", disabled=query_fp is None):
        scan_id = str(uuid.uuid4())
        append_event(user["username"], "scan_start", {
            "scan_id": scan_id, "mode": "general" if mode.startswith("General") else "custom",
            "query_sha256": query_fp["sha256"], "categories": sel_cats, "n_sources": len(selected),
            "inaccessible": inaccessible, "ranks": int(n_ranks)})
        try:
            if launcher:
                args = ["--query-sha", query_fp["sha256"], "--query-phash", query_fp["phash64"],
                        "--inaccessible", ",".join(inaccessible)]
                if mode.startswith("Custom"):
                    args += ["--mode", "custom", "--categories", ",".join(cats), "--files", ",".join(files)]
                with st.spinner(f"Running MPI scan on {n_ranks} ranks..."):
                    res = run_via_subprocess(launcher, int(n_ranks), args)
            else:
                bar = st.progress(0.0, text="Scanning...")
                res = run_search(query_fp, selected, CORPORA_DIR, inaccessible,
                                 progress=lambda i, n: bar.progress(i / n, text=f"Scanned {i}/{n}"))
                res["evaluation"] = evaluate(res)
                res["execution"] = "in-process, 1 rank"
        except Exception as exc:
            append_event(user["username"], "scan_finish", {"scan_id": scan_id, "status": "error"})
            st.error(f"Scan failed: {exc}")
            return
        t = res["summary"]["total"]
        ev = res.get("evaluation") or {}
        append_event(user["username"], "scan_finish", {
            "scan_id": scan_id, "status": "ok", "matches": t["match"], "no_match": t["no_match"],
            "inaccessible": t["inaccessible"], "wall_time_s": res["wall_time_s"],
            "backend": res["backend"], "fp": ev.get("fp"), "fn": ev.get("fn")})
        st.session_state["last_scan"] = res

    if "last_scan" in st.session_state:
        render_result(st.session_state["last_scan"])


def main() -> None:
    init_db()
    render_environment_banners()
    st.header("Scan SIMULATED sources")
    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to scan.")
        return
    render_seed_section()
    st.divider()
    render_scan_section(user)


if __name__ == "__main__":
    main()
