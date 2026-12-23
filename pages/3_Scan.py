"""Page 3: Seed SIMULATED demo data, run MPI search (SIMULATED + LIVE + Onion Lab), and assess deepfakes."""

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
from deepguard.sources.authorized_url import (
    AUTHORIZED_URL_LABEL,
    AuthorizationRequiredError,
    discover_authorized_url_candidates,
)
from deepguard.sources.live_openverse import OPENVERSE_LABEL, discover_openverse_candidates
from deepguard.sources.live_wikimedia import WIKIMEDIA_LABEL, discover_wikimedia_candidates
from deepguard.sources.reverse_image import (
    REVERSE_IMAGE_LABEL,
    ReverseImageConsentError,
    discover_reverse_image_candidates,
    resolve_reverse_image_provider,
)
from deepguard.ui import render_environment_banners
from onion_lab.start_lab import (
    RUNTIME_STATE_FILE,
    TOR_FALLBACK_BANNER,
    TOR_SOURCE_LABEL,
    start_lab,
    stop_lab,
    stop_service,
)

st.set_page_config(page_title="DeepGuard — Scan & Detect", page_icon="🔎", layout="wide")
ROOT = Path(__file__).resolve().parent.parent
QUERY_OPTIONS = ("Seeded query A (SIMULATED)", "Seeded no-match query B (SIMULATED)", "One of my vault images")


def render_seed_section() -> None:
    st.subheader("Demo data (SIMULATED)")
    st.caption("Default corpora are SIMULATED: synthetic Pillow images, no real people, no real URLs (works offline).")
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


def get_query(user: dict) -> dict:
    """Return query info: {fp, label, raw, image_id, vault_image_id, is_public_test_image}."""
    from deepguard.search_mpi import fingerprint_bytes

    choice = st.radio("Query image", QUERY_OPTIONS, horizontal=True)
    if choice == QUERY_OPTIONS[2]:
        from deepguard.vault import get_vault_image_bytes, list_vault_images

        items = list_vault_images(user["id"])
        if not items:
            st.warning("Your vault is empty. Upload an image on the Vault page first.")
            return {
                "fp": None,
                "label": "vault",
                "raw": None,
                "image_id": "none",
                "vault_image_id": None,
                "is_public_test_image": False,
            }
        by_label = {
            f"{i['filename']} ({i['image_id'][:8]}) "
            f"[{'public test' if i.get('is_public_test_image') else 'private'}]": i
            for i in items
        }
        chosen = by_label[st.selectbox("Vault image", list(by_label))]
        image_id = chosen["image_id"]
        raw = get_vault_image_bytes(user["id"], image_id)  # decrypted in memory only
        return {
            "fp": fingerprint_bytes(raw) if raw else None,
            "label": f"vault:{image_id}",
            "raw": raw,
            "image_id": image_id,
            "vault_image_id": image_id,
            "is_public_test_image": bool(chosen.get("is_public_test_image")),
        }

    rel = "query/query.png" if choice == QUERY_OPTIONS[0] else "query/query_nomatch.png"
    path = CORPORA_DIR / rel
    if not path.exists():
        st.warning("Seeded queries not found. Click **Seed demo data** first.")
        return {
            "fp": None,
            "label": rel,
            "raw": None,
            "image_id": rel,
            "vault_image_id": None,
            "is_public_test_image": False,
        }
    raw = path.read_bytes()
    return {
        "fp": fingerprint_bytes(raw),
        "label": rel,
        "raw": raw,
        "image_id": f"seeded:{rel}",
        "vault_image_id": None,
        "is_public_test_image": True,  # synthetic Pillow demo image (still requires consent checkbox!)
    }


def _onion_runtime_snapshot() -> dict:
    if not RUNTIME_STATE_FILE.exists():
        return {"running": False, "status": "inaccessible", "mode": "stopped", "banner": None, "services": {}}
    try:
        data = json.loads(RUNTIME_STATE_FILE.read_text(encoding="utf-8"))
        svcs = data.get("services") or {}
        any_up = any(not s.get("stopped_for_demo") for s in svcs.values())
        return {
            "running": True,
            "status": "ok" if any_up else "inaccessible",
            "mode": data.get("mode", "local_simulation"),
            "banner": data.get("banner"),
            "services": svcs,
        }
    except Exception:
        return {"running": False, "status": "inaccessible", "mode": "error", "banner": None, "services": {}}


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
    if res.get("onion_banner"):
        st.warning(f"⚠️ {res['onion_banner']}")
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

    if res.get("source_status_rows"):
        st.write("**Selected External / Live / Onion Source Status (`ok` / `inaccessible`)**")
        st.dataframe(res["source_status_rows"], width="stretch", hide_index=True)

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
                "source_label": r.get("source_label", "SIMULATED"),
                "source_category": r["source_category"],
                "source_ref": r["source_ref"],
                "match_similarity_pct": r["similarity"],
                "exact_sha256": r["exact_sha256"],
                "deepfake_likelihood_pct": r.get("deepfake_likelihood_pct"),
                "deepfake_assessment": r.get("deepfake_label"),
                "detector_device": r.get("detector_device"),
                "detector_model": r.get("detector_model"),
                "license": r.get("license", ""),
                "creator": r.get("creator", ""),
                "candidate_id": r["rel"],
                "sha256": r["sha256"],
                "detector_error": r.get("detector_error") or "",
            }
            for r in res["results"]
            if r.get("qualifies") and r.get("status") == "match"
        ]
        if qualifying_rows:
            st.write("**Match Score & Deepfake Likelihood (Side by Side)**")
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
    st.write("**Accuracy vs ground_truth.json (SIMULATED corpus items)**")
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
        "license",
        "creator",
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


def _render_reverse_image_controls(qinfo: dict, key_prefix: str) -> tuple[bool, bool, bool]:
    """Render OFF-by-default reverse-image controls; return (enabled, marked_public_test, consent)."""
    provider_name, api_key = resolve_reverse_image_provider()
    use_rev = st.checkbox(f"`{REVERSE_IMAGE_LABEL}` (OFF by default)", value=False, key=f"{key_prefix}_rev")
    key_status = f"provider=`{provider_name}`" if api_key else "no API key set -> reports `inaccessible`"
    st.caption(f"Status: **OFF by default** ({key_status}; uploads consented test image to provider)")
    if not use_rev:
        return False, False, False

    if qinfo["vault_image_id"] is not None and not qinfo["is_public_test_image"]:
        st.error(
            "This Vault image is PRIVATE and lacks the `'test image, safe to share publicly'` mark. "
            "Open **1_Vault** to explicitly mark a test image before enabling reverse-image search."
        )
        return True, False, False

    marked_public = st.checkbox(
        "Confirm mark: 'test image, safe to share publicly' (never use private personal photos)",
        value=False,
        key=f"{key_prefix}_rev_mark",
    )
    consent = st.checkbox(
        "I explicitly consent to sending this public test image to the configured reverse-image provider",
        value=False,
        key=f"{key_prefix}_rev_consent",
    )
    return True, marked_public, consent


def render_scan_section(user: dict) -> None:
    from deepguard.search_mpi import ScanSelectionError, evaluate, load_sources, run_search, select_candidates

    st.subheader("Near-duplicate scan & deepfake assessment")
    sources = load_sources()
    if not sources:
        st.info("No corpora found. Click **Seed demo data** first.")
        return

    qinfo = get_query(user)
    query_fp = qinfo["fp"]
    if qinfo["raw"]:
        st.image(qinfo["raw"], caption=f"Query: {qinfo['label']}", width=160)

    mode = st.radio("Scan type", ("General Scan (all 4 SIMULATED categories)", "Custom Scan"), horizontal=True)
    cats, files = [], []

    use_openverse = False
    openverse_kw = "abstract geometric pattern"
    openverse_limit = 10

    use_wikimedia = False
    wikimedia_kw = "abstract geometric pattern"
    wikimedia_limit = 10

    use_reverse = False
    rev_marked_public = False
    rev_consent = False

    use_auth_url = False
    auth_urls_text = ""
    auth_confirmed = False

    use_onion_lab = False
    onion_snap = _onion_runtime_snapshot()

    if mode.startswith("General"):
        st.markdown("**Optional Live Sources (OFF by default — SIMULATED offline scan runs by default)**")
        g1, g2, g3 = st.columns(3)
        with g1:
            use_openverse = st.checkbox(f"`{OPENVERSE_LABEL}`", value=False, key="gen_ov")
            st.caption("Keywords only; thumbnails in RAM.")
            if use_openverse:
                openverse_kw = st.text_input("Openverse keywords", value=openverse_kw, key="gen_ov_kw")
                openverse_limit = int(st.number_input("Max Openverse (<=30)", 1, 30, 10, key="gen_ov_lim"))
        with g2:
            use_wikimedia = st.checkbox(f"`{WIKIMEDIA_LABEL}`", value=False, key="gen_wm")
            st.caption("Keywords only; File namespace thumbnails in RAM.")
            if use_wikimedia:
                wikimedia_kw = st.text_input("Wikimedia keywords", value=wikimedia_kw, key="gen_wm_kw")
                wikimedia_limit = int(st.number_input("Max Wikimedia (<=30)", 1, 30, 10, key="gen_wm_lim"))
        with g3:
            use_reverse, rev_marked_public, rev_consent = _render_reverse_image_controls(qinfo, "gen")
    else:
        st.markdown("**1. SIMULATED Local Corpora**")
        cats = st.multiselect("SIMULATED categories", CATEGORIES)
        by_rel = {f"{s['rel']} — {s['source_ref']} [SIMULATED]": s["rel"] for s in sources}
        files = [by_rel[x] for x in st.multiselect("Individual SIMULATED sources", list(by_rel))]

        st.markdown("**2. Live & Self-Hosted Onion Sources**")
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            use_openverse = st.checkbox(f"`{OPENVERSE_LABEL}`", value=False, key="cust_ov")
            st.caption("Status: **on-demand** (`api.openverse.org`, keywords only, in-memory thumbnails)")
            if use_openverse:
                openverse_kw = st.text_input("Openverse keywords", value=openverse_kw, key="cust_ov_kw")
                openverse_limit = int(st.number_input("Page size (<=30)", 1, 30, 10, key="cust_ov_lim"))

        with r1c2:
            use_wikimedia = st.checkbox(f"`{WIKIMEDIA_LABEL}`", value=False, key="cust_wm")
            st.caption("Status: **on-demand** (`commons.wikimedia.org`, keywords only, in-memory thumbnails)")
            if use_wikimedia:
                wikimedia_kw = st.text_input("Wikimedia keywords", value=wikimedia_kw, key="cust_wm_kw")
                wikimedia_limit = int(st.number_input("Max results (<=30)", 1, 30, 10, key="cust_wm_lim"))

        with r1c3:
            use_reverse, rev_marked_public, rev_consent = _render_reverse_image_controls(qinfo, "cust")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            use_auth_url = st.checkbox(f"`{AUTHORIZED_URL_LABEL}`", value=False, key="cust_au")
            st.caption("Status: **requires ownership consent** (same-domain, robots.txt, DNS SSRF guard)")
            if use_auth_url:
                auth_urls_text = st.text_area(
                    "Authorized page URLs (one per line)",
                    placeholder="https://example.com",
                    height=80,
                )
                auth_confirmed = st.checkbox(
                    "I own or am authorized to scan this site",
                    value=False,
                    key="cust_au_consent",
                )

        with r2c2:
            use_onion_lab = st.checkbox(f"`{TOR_SOURCE_LABEL}`", value=False, key="cust_tor")
            st.caption(f"Runtime status: **{onion_snap['status']}** (mode: `{onion_snap['mode']}`)")
            if onion_snap.get("banner"):
                st.warning(onion_snap["banner"])
            with st.expander("Manage self-hosted Onion Lab (127.0.0.1 only)", expanded=False):
                st.caption("Never uses Tor on Windows laptop; starts 2 local 127.0.0.1 synthetic servers.")
                b1, b2, b3 = st.columns(3)
                if b1.button("Start lab", key="btn_start_onion"):
                    start_lab(no_tor=True if os.name == "nt" else None, publish_timeout_s=30.0)
                    st.rerun()
                if b2.button("Stop svc 2", key="btn_stop_svc2", disabled=not onion_snap["running"]):
                    stop_service(2)
                    st.rerun()
                if b3.button("Stop lab", key="btn_stop_onion", disabled=not onion_snap["running"]):
                    stop_lab()
                    st.rerun()

    col_inacc, col_thresh = st.columns(2)
    with col_inacc:
        inacc_opts = ["(none)", *CATEGORIES, *[s["rel"] for s in sources]]
        inacc = st.selectbox("Mark one SIMULATED source inaccessible (demo)", inacc_opts)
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

    has_external_tick = use_openverse or use_wikimedia or use_reverse or use_auth_url or use_onion_lab
    if mode.startswith("Custom") and not cats and not files and not has_external_tick:
        st.error("Custom scan: select at least one SIMULATED category, individual source, or live/onion source.")
        return

    local_preview = (
        sources
        if mode.startswith("General")
        else [s for s in sources if s["source_category"] in cats or s["rel"] in files]
    )
    active_labels = []
    if local_preview:
        active_labels.append(f"{len(local_preview)} SIMULATED corpus files")
    if use_openverse:
        active_labels.append(OPENVERSE_LABEL)
    if use_wikimedia:
        active_labels.append(WIKIMEDIA_LABEL)
    if use_reverse:
        active_labels.append(REVERSE_IMAGE_LABEL)
    if use_auth_url:
        active_labels.append(AUTHORIZED_URL_LABEL)
    if use_onion_lab:
        active_labels.append(TOR_SOURCE_LABEL)
    st.write(f"**Selected scope:** {', '.join(active_labels)}")
    if inaccessible:
        st.write(f"**Unavailable (demo):** `{inaccessible[0]}`")

    if st.button("Run scan", type="primary", disabled=query_fp is None):
        extra_candidates: list[dict] = []
        source_status_rows: list[dict] = []
        onion_banner: str | None = None

        # 1. Optional Openverse discovery
        if use_openverse:
            disc = discover_openverse_candidates(openverse_kw, page_size=openverse_limit)
            source_status_rows.append({
                "source": "openverse",
                "label": OPENVERSE_LABEL,
                "status": "ok" if disc["status"] == "ok" else "inaccessible",
                "discovered_urls": len(disc.get("candidates", [])),
                "detail": disc.get("reason") or f"query='{openverse_kw}'",
            })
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

        # 2. Optional Wikimedia Commons discovery
        if use_wikimedia:
            disc_wm = discover_wikimedia_candidates(wikimedia_kw, limit=wikimedia_limit)
            source_status_rows.append({
                "source": "wikimedia_commons",
                "label": WIKIMEDIA_LABEL,
                "status": "ok" if disc_wm["status"] == "ok" else "inaccessible",
                "discovered_urls": len(disc_wm.get("candidates", [])),
                "detail": disc_wm.get("reason") or f"query='{wikimedia_kw}'",
            })
            if disc_wm["status"] == "ok":
                extra_candidates.extend(disc_wm["candidates"])
            else:
                st.warning(f"{WIKIMEDIA_LABEL}: {disc_wm['reason']}")
                extra_candidates.append({
                    "rel": "live_wikimedia/discovery_inaccessible",
                    "source_category": "live_wikimedia",
                    "source_label": WIKIMEDIA_LABEL,
                    "simulated": False,
                    "is_remote": True,
                    "fetch_kind": "inaccessible_precheck",
                    "ref_type": "url",
                    "source_ref": "https://commons.wikimedia.org/w/api.php",
                    "precheck_reason": disc_wm["reason"],
                })

        # 3. Optional Consented Reverse-Image Search (hard-blocks without mark + consent)
        if use_reverse:
            try:
                disc_rev = discover_reverse_image_candidates(
                    image_bytes=qinfo["raw"] or b"",
                    image_id=qinfo["image_id"],
                    is_marked_public_test=bool(qinfo["is_public_test_image"] and rev_marked_public),
                    consent_confirmed=rev_consent,
                    user=user["username"],
                    vault_user_id=user["id"] if qinfo["vault_image_id"] else None,
                    vault_image_id=qinfo["vault_image_id"],
                )
            except ReverseImageConsentError as exc:
                st.error(str(exc))
                return

            source_status_rows.append({
                "source": f"reverse_image ({disc_rev.get('provider', 'unconfigured')})",
                "label": REVERSE_IMAGE_LABEL,
                "status": "ok" if disc_rev["status"] == "ok" else "inaccessible",
                "discovered_urls": len(disc_rev.get("candidates", [])),
                "detail": disc_rev.get("reason") or f"provider={disc_rev.get('provider')}",
            })
            if disc_rev["status"] == "ok":
                extra_candidates.extend(disc_rev["candidates"])
            else:
                st.warning(f"{REVERSE_IMAGE_LABEL}: {disc_rev['reason']}")
                extra_candidates.append({
                    "rel": "reverse_image/provider_inaccessible",
                    "source_category": "reverse_image",
                    "source_label": REVERSE_IMAGE_LABEL,
                    "simulated": False,
                    "is_remote": True,
                    "fetch_kind": "inaccessible_precheck",
                    "ref_type": "url",
                    "source_ref": f"reverse_image://{disc_rev.get('provider', 'unconfigured')}",
                    "precheck_reason": disc_rev["reason"],
                })

        # 4. Optional Authorized URL discovery (blocks & writes audit event without consent checkbox!)
        if use_auth_url:
            raw_urls = [u.strip() for line in auth_urls_text.splitlines() for u in line.split(",") if u.strip()]
            if not raw_urls:
                st.error(f"{AUTHORIZED_URL_LABEL}: enter at least one http/https URL.")
                return
            try:
                disc_au = discover_authorized_url_candidates(
                    raw_urls,
                    authorized_confirmed=auth_confirmed,
                    user=user["username"],
                )
            except AuthorizationRequiredError as exc:
                st.error(str(exc))
                return
            for p in disc_au["pages"]:
                source_status_rows.append({
                    "source": p["url"],
                    "label": AUTHORIZED_URL_LABEL,
                    "status": p["status"],
                    "discovered_urls": p.get("images_discovered", 0),
                    "detail": p.get("reason", ""),
                })
            extra_candidates.extend(disc_au["candidates"])

        # 5. Optional Self-Hosted Onion Lab discovery
        if use_onion_lab:
            from crawler.tor_source import discover_onion_lab_candidates

            disc_tor = discover_onion_lab_candidates()
            onion_banner = disc_tor.get("banner")
            if disc_tor["services"]:
                for svc in disc_tor["services"]:
                    source_status_rows.append({
                        "source": f"{svc['service']} ({svc.get('onion') or svc.get('active_url', 'local')})",
                        "label": TOR_SOURCE_LABEL,
                        "status": svc["status"],
                        "discovered_urls": svc.get("images", 0),
                        "detail": svc.get("reason")
                        or (TOR_FALLBACK_BANNER if svc.get("local_fallback") else "Tor SOCKS5h"),
                    })
            else:
                source_status_rows.append({
                    "source": "onion_lab",
                    "label": TOR_SOURCE_LABEL,
                    "status": "inaccessible",
                    "discovered_urls": 0,
                    "detail": disc_tor.get("reason", "Onion Lab not running"),
                })
                extra_candidates.append({
                    "rel": "onion_lab/not_started",
                    "source_category": "onion_lab",
                    "source_label": TOR_SOURCE_LABEL,
                    "simulated": True,
                    "is_remote": True,
                    "fetch_kind": "inaccessible_precheck",
                    "ref_type": "url",
                    "source_ref": "onion_lab://not_started",
                    "precheck_reason": disc_tor.get("reason", "Onion Lab not started"),
                })
            extra_candidates.extend(disc_tor["candidates"])

        try:
            scan_selected = select_candidates(
                sources,
                "general" if mode.startswith("General") else "custom",
                cats,
                files,
                extra_candidates=extra_candidates,
            )
        except ScanSelectionError as exc:
            st.error(str(exc))
            return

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
        res["source_status_rows"] = source_status_rows
        res["onion_banner"] = onion_banner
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
    st.header("Scan SIMULATED & Optional Live / Self-Hosted Sources")
    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to scan.")
        return
    render_seed_section()
    st.divider()
    render_scan_section(user)


if __name__ == "__main__":
    main()
