"""Page 3: Seed SIMULATED demo data, run MPI search, and assess deepfake likelihood."""

from __future__ import annotations

import base64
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

st.set_page_config(page_title="DeepGuard — Scan & Detect", page_icon="🔎", layout="wide")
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


def run_detection_on_matches(user: dict, scan_id: str, res: dict, det_threshold: float) -> None:
    """Run CUDA (or labeled CPU fallback) deepfake detection on qualifying scan matches."""
    from deepguard.detector_cuda import detect_images

    qualifying = [r for r in res["results"] if r.get("qualifies") and r.get("status") == "match"]
    det_inputs = []
    for r in qualifying:
        img_path = CORPORA_DIR / r["rel"]
        if img_path.exists():
            raw_bytes = img_path.read_bytes()
        elif r.get("thumbnail_b64_jpeg"):
            raw_bytes = base64.b64decode(r["thumbnail_b64_jpeg"])
        else:
            raw_bytes = b""
        det_inputs.append({"id": r["rel"], "bytes": raw_bytes})

    det_out = detect_images(det_inputs, threshold=det_threshold)
    by_id = {d["id"]: d for d in det_out["results"]}

    for r in res["results"]:
        d = by_id.get(r["rel"])
        if d is not None:
            r["deepfake_likelihood_pct"] = d["likelihood_pct"]
            r["deepfake_label"] = d["label"]
            r["detector_model"] = d["model_name"]
            r["detector_device"] = d["device"].upper()
            r["detector_error"] = d["error"]
        else:
            r["deepfake_likelihood_pct"] = None
            r["deepfake_label"] = None
            r["detector_model"] = None
            r["detector_device"] = None
            r["detector_error"] = None

    res["detection"] = {
        "device": det_out["device"],
        "is_cuda": det_out["is_cuda"],
        "backend": det_out["backend"],
        "model_name": det_out["model_name"],
        "hf_model_id": det_out["hf_model_id"],
        "threshold": det_out["threshold"],
        "uncertain_band": det_out["uncertain_band"],
        "banner": det_out["banner"],
        "disclaimer": det_out["disclaimer"],
        "preprocess_ms": det_out["preprocess_ms"],
        "inference_ms": det_out["inference_ms"],
        "assessed_count": len(det_inputs),
    }

    label_counts: dict[str, int] = {}
    for d in det_out["results"]:
        lbl = str(d["label"])
        label_counts[lbl] = label_counts.get(lbl, 0) + 1

    append_event(
        user["username"],
        "detect",
        {
            "scan_id": scan_id,
            "assessed_count": len(det_inputs),
            "candidate_sha256s": [d["sha256"] for d in det_out["results"] if d.get("sha256")],
            "device": det_out["device"],
            "model_name": det_out["model_name"],
            "threshold": det_out["threshold"],
            "label_counts": label_counts,
            "preprocess_ms": det_out["preprocess_ms"],
            "inference_ms": det_out["inference_ms"],
        },
    )


def render_result(res: dict) -> None:
    st.subheader("Results")
    st.info(f"Executed via **{res['execution']}** — backend: `{res['backend']}`")
    st.warning(
        f"⚠️ {res['threshold_note']}. Qualifies if SHA-256 matches exactly OR similarity ≥ "
        f"{res['threshold']:.0f}%."
    )
    c1, c2, c3, c4 = st.columns(4)
    t = res["summary"]["total"]
    c1.metric("Wall time (MPI_Wtime, incl. gather)", f"{res['wall_time_s']:.4f} s")
    c2.metric("Matches", t["match"])
    c3.metric("No match", t["no_match"])
    c4.metric("Inaccessible", t["inaccessible"])
    tm = res.get("timing")
    if tm:
        st.caption(
            f"Worker timing breakdown — Local corpus compute (max rank): `{tm['max_local_compute_s']:.4f} s` "
            f"(`{tm['local_items_processed']}` items) | I/O-bound remote URL fetch+fingerprint (max rank): "
            f"`{tm['max_remote_io_s']:.4f} s` (`{tm['remote_url_items_processed']}` URLs)"
        )

    det = res.get("detection")
    if det:
        st.subheader("Deepfake Assessment on Qualifying Matches")
        if det.get("banner"):
            st.warning(f"⚠️ {det['banner']}")
        st.caption(
            f"**Classifier Model:** `{det['model_name']}` | "
            f"**Execution Device:** `{det['device'].upper()}` (`{det['backend']}`) | "
            f"**Decision Threshold:** `{det['threshold']:.0f}%` (±`{det['uncertain_band']:.0f}%` uncertain band) | "
            f"**Preprocess / Inference:** `{det['preprocess_ms']:.2f} ms` / `{det['inference_ms']:.2f} ms`"
        )
        st.info(f"ℹ️ {det['disclaimer']}")

        qualifying_rows = [
            {
                "source_label": "SIMULATED",
                "source_category": r["source_category"],
                "source_ref": r["source_ref"],
                "match_similarity_pct": r["similarity"],
                "exact_sha256": r["exact_sha256"],
                "deepfake_likelihood_pct": r.get("deepfake_likelihood_pct"),
                "deepfake_assessment": r.get("deepfake_label"),
                "detector_device": r.get("detector_device"),
                "detector_model": r.get("detector_model"),
                "candidate_id": r["rel"],
                "sha256": r["sha256"],
                "detector_error": r.get("detector_error") or "",
            }
            for r in res["results"]
            if r.get("qualifies") and r.get("status") == "match"
        ]
        if qualifying_rows:
            st.write("**Match Score & Deepfake Likelihood (Side by Side — SIMULATED sources)**")
            st.dataframe(qualifying_rows, width="stretch", hide_index=True)
        else:
            st.caption("No qualifying matches reached the scan threshold, so 0 images were sent to the detector.")

    st.write("**Per-source status**")
    st.dataframe(
        [{"source_category": k, **v} for k, v in res["summary"]["by_category"].items()],
        width="stretch",
        hide_index=True,
    )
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
            st.write(
                "True matches not scanned (inaccessible): "
                f"`{', '.join(ev['true_matches_in_inaccessible_sources'])}`"
            )

    cols = [
        "status",
        "source_label",
        "similarity",
        "exact_sha256",
        "deepfake_likelihood_pct",
        "deepfake_label",
        "detector_device",
        "source_category",
        "ref_type",
        "source_ref",
        "rel",
        "collected_at",
        "scanned_at_utc",
        "rank",
        "hamming",
        "phash64",
        "sha256",
        "reason",
    ]
    st.write("**All candidates**")
    st.dataframe([{k: r.get(k) for k in cols} for r in res["results"]], width="stretch", hide_index=True)


def render_scan_section(user: dict) -> None:
    from deepguard.search_mpi import ScanSelectionError, evaluate, load_sources, run_search, select_candidates

    st.subheader("Near-duplicate scan & deepfake assessment")
    sources = load_sources()
    if not sources:
        st.info("No corpora found. Click **Seed demo data** first.")
        return

    query_fp, query_label, raw = get_query(user)
    if raw:
        st.image(raw, caption=f"Query: {query_label}", width=160)

    mode = st.radio("Scan type", ("General Scan (all 4 categories)", "Custom Scan"), horizontal=True)
    cats, files = [], []
    include_live_general = False
    openverse_kw = ""
    openverse_limit = 10
    if mode.startswith("General"):
        include_live_general = st.checkbox(
            "Also include LIVE Openverse public-licensed image search (optional; keywords only, no image upload)",
            value=False,
        )
        if include_live_general:
            c_kw, c_lim = st.columns([3, 1])
            with c_kw:
                openverse_kw = st.text_input("Openverse search keywords", value="abstract geometric pattern")
            with c_lim:
                openverse_limit = int(st.number_input("Max Openverse thumbnails (<=30)", 1, 30, 10))
    if mode.startswith("Custom"):
        cats = st.multiselect("Categories", CATEGORIES)
        by_rel = {f"{s['rel']} — {s['source_ref']}": s["rel"] for s in sources}
        files = [by_rel[x] for x in st.multiselect("Individual sources", list(by_rel))]

    col_inacc, col_thresh = st.columns(2)
    with col_inacc:
        inacc_opts = ["(none)", *CATEGORIES, *[s["rel"] for s in sources]]
        inacc = st.selectbox("Mark one source inaccessible (demo)", inacc_opts)
        inaccessible = [] if inacc == "(none)" else [inacc]
    with col_thresh:
        det_threshold = float(
            st.slider(
                "Deepfake classification threshold (%)",
                min_value=10,
                max_value=90,
                value=50,
                step=5,
                help="Default 50% (±10% uncertain band). Score is a model output, not proof of manipulation.",
            )
        )

    launcher = mpi_launcher()
    if launcher:
        n_ranks = st.number_input("MPI ranks", 1, 8, 2)
        st.caption(f"MPI launcher found: `{launcher}` — scan runs as a subprocess.")
    else:
        n_ranks = 1
        st.caption(
            "mpiexec/mpirun + mpi4py not available: scan runs **1 rank in-process** "
            "(same code path, single-process communicator)."
        )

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
        extra_candidates: list[dict] = []
        if include_live_general:
            from deepguard.sources.live_openverse import OPENVERSE_LABEL, discover_openverse_candidates

            disc = discover_openverse_candidates(openverse_kw, page_size=openverse_limit)
            if disc["status"] == "ok":
                extra_candidates.extend(disc["candidates"])
            else:
                st.warning(f"{OPENVERSE_LABEL}: {disc['reason']}")
                extra_candidates.append({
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

        scan_selected = select_candidates(
            sources,
            "general" if mode.startswith("General") else "custom",
            cats,
            files,
            extra_candidates=extra_candidates,
        )
        scan_cats = sorted({s["source_category"] for s in scan_selected})
        scan_id = str(uuid.uuid4())
        append_event(
            user["username"],
            "scan_start",
            {
                "scan_id": scan_id,
                "mode": "general" if mode.startswith("General") else "custom",
                "query_sha256": query_fp["sha256"],
                "categories": scan_cats,
                "n_sources": len(scan_selected),
                "inaccessible": inaccessible,
                "ranks": int(n_ranks),
            },
        )
        extra_json_path: Path | None = None
        try:
            if launcher:
                args = [
                    "--query-sha",
                    query_fp["sha256"],
                    "--query-phash",
                    query_fp["phash64"],
                    "--inaccessible",
                    ",".join(inaccessible),
                ]
                if extra_candidates:
                    extra_json_path = Path(tempfile.mkdtemp()) / "extra_candidates.json"
                    extra_json_path.write_text(json.dumps(extra_candidates), encoding="utf-8")
                    args += ["--extra-candidates-json", str(extra_json_path)]
                if mode.startswith("Custom"):
                    args += ["--mode", "custom", "--categories", ",".join(cats), "--files", ",".join(files)]
                with st.spinner(f"Running MPI scan on {n_ranks} ranks..."):
                    res = run_via_subprocess(launcher, int(n_ranks), args)
            else:
                bar = st.progress(0.0, text="Scanning...")
                res = run_search(
                    query_fp,
                    scan_selected,
                    CORPORA_DIR,
                    inaccessible,
                    progress=lambda i, n: bar.progress(i / n, text=f"Scanned {i}/{n}"),
                )
                res["evaluation"] = evaluate(res)
                res["execution"] = "in-process, 1 rank"
        except Exception as exc:
            append_event(user["username"], "scan_finish", {"scan_id": scan_id, "status": "error"})
            st.error(f"Scan failed: {exc}")
            return
        finally:
            if extra_json_path is not None:
                extra_json_path.unlink(missing_ok=True)

        res["scan_id"] = scan_id
        t = res["summary"]["total"]
        ev = res.get("evaluation") or {}
        append_event(
            user["username"],
            "scan_finish",
            {
                "scan_id": scan_id,
                "status": "ok",
                "matches": t["match"],
                "no_match": t["no_match"],
                "inaccessible": t["inaccessible"],
                "wall_time_s": res["wall_time_s"],
                "backend": res["backend"],
                "fp": ev.get("fp"),
                "fn": ev.get("fn"),
            },
        )

        run_detection_on_matches(user, scan_id, res, det_threshold)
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
