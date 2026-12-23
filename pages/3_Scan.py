"""Page 3: Guided Scan & Deepfake Assessment with live 5-stage stepper and colored status badges."""

from __future__ import annotations

import base64
import html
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
from deepguard.theme import (
    explainer,
    hero,
    inject_theme,
    render_scan_stepper_html,
    source_label_badge,
    status_badge,
    step_card,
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

st.set_page_config(page_title="DeepGuard — 3 · Scan & Detect", page_icon="🔎", layout="wide")
ROOT = Path(__file__).resolve().parent.parent
QUERY_OPTIONS = ("Seeded query A (SIMULATED)", "Seeded no-match query B (SIMULATED)", "One of my vault images")


def render_seed_section() -> None:
    step_card(
        "A",
        "Prepare Deterministic Demo Collection (SIMULATED)",
        "Generates synthetic geometric test images (never real people) across 4 simulated categories plus "
        "exact, resized, edited, and metadata-stripped test cases. Works 100% offline.",
        badge_html=status_badge("SIMULATED", "simulated"),
    )
    if st.button(
        "Seed demo data",
        help="Builds (or resets) the deterministic 45-image simulated test set and ground_truth.json. Running twice produces identical files.",
    ):
        from deepguard.seeder import seed_demo

        rows = seed_demo()
        st.success(f"Prepared {len(rows)} deterministic SIMULATED test files.")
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

    choice = st.radio(
        "Choose the reference photo to search for",
        QUERY_OPTIONS,
        horizontal=True,
        help="Pick one of the synthetic demo queries or select an encrypted photo from your personal Vault.",
    )
    if choice == QUERY_OPTIONS[2]:
        from deepguard.vault import get_vault_image_bytes, list_vault_images

        items = list_vault_images(user["id"])
        if not items:
            st.warning("Your vault is empty. Upload an image on 1 · Vault first, or use Seeded query A.")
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
        chosen = by_label[st.selectbox("Vault photo", list(by_label))]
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
        st.warning("Demo queries not found yet. Click **Seed demo data** above first.")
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
        "is_public_test_image": True,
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


def _render_source_badge_table(res: dict) -> None:
    """Render an HTML table showing every scanned source with SIMULATED/LIVE & ok/inaccessible pills."""
    rows_html = []
    for cat, stats in res["summary"]["by_category"].items():
        lbl_pill = source_label_badge(stats.get("source_label", "SIMULATED"))
        if stats["inaccessible"] > 0 and stats["match"] == 0 and stats["no_match"] == 0:
            st_pill = status_badge("inaccessible", "inaccessible")
        elif stats["inaccessible"] > 0:
            st_pill = f"{status_badge('partial', 'warning')} {status_badge(str(stats['inaccessible']) + ' unreachable', 'inaccessible')}"
        else:
            st_pill = status_badge("ok", "ok")

        rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(cat)}</strong></td>"
            f"<td>{lbl_pill}</td>"
            f"<td>{st_pill}</td>"
            f"<td>{stats['selected']}</td>"
            f"<td><strong>{stats['match']}</strong></td>"
            f"<td>{stats['no_match']}</td>"
            f"<td>{stats['inaccessible']}</td>"
            f"</tr>"
        )

    for ext in res.get("source_status_rows") or []:
        # Only add external discovery row if not already summarized with 0 items
        if ext.get("discovered_urls", 0) == 0 and ext.get("status") != "ok":
            lbl_pill = source_label_badge(ext.get("label", "LIVE"))
            st_pill = status_badge(ext.get("status", "inaccessible"), ext.get("status", "inaccessible"))
            rows_html.append(
                f"<tr>"
                f"<td><strong>{html.escape(str(ext.get('source')))}</strong> "
                f"<span style='font-size:0.78rem;'>({html.escape(str(ext.get('detail', '')))})</span></td>"
                f"<td>{lbl_pill}</td>"
                f"<td>{st_pill}</td>"
                f"<td>0</td><td>0</td><td>0</td><td>1</td>"
                f"</tr>"
            )

    st.markdown(
        '<table class="dg-table">'
        "<thead><tr>"
        "<th>Source Collection</th><th>Origin Badge</th><th>Status</th>"
        "<th>Checked</th><th>Qualifying</th><th>No Match</th><th>Unreachable</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>",
        unsafe_allow_html=True,
    )


def render_result(res: dict) -> None:
    t = res["summary"]["total"]
    by_cat = res["summary"]["by_category"]
    unreachable_sources = sum(
        1 for v in by_cat.values() if v["inaccessible"] > 0 and v["match"] == 0 and v["no_match"] == 0
    )

    # Plain-language summary card ("4 of 45 images qualify; 41 did not match; 0 sources unreachable")
    plain_summary = (
        f"{t['match']} of {t['selected']} {'image qualifies' if t['match'] == 1 else 'images qualify'}; "
        f"{t['no_match']} did not match; "
        f"{unreachable_sources} {'source' if unreachable_sources == 1 else 'sources'} unreachable"
        + (f" ({t['inaccessible']} unavailable items)." if t["inaccessible"] else ".")
    )

    st.markdown(
        f'<div class="dg-card" style="border-left:5px solid #6D0808;">'
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.5rem;">'
        f'<div><div style="font-size:0.73rem;font-weight:800;text-transform:uppercase;'
        f'letter-spacing:0.08em;color:#6D0808;">Plain-Language Scan Summary</div>'
        f'<div style="font-size:1.22rem;font-weight:800;color:#2D0000;margin-top:0.15rem;">'
        f"{html.escape(plain_summary)}</div></div>"
        f"<div>{status_badge(res['execution'], 'neutral')}</div>"
        f"</div>"
        f'<div style="font-size:0.86rem;margin-top:0.45rem;">'
        f"Rule used: exact SHA-256 file match OR visual similarity ≥ <strong>{res['threshold']:.0f}%</strong> "
        f"(<em>{html.escape(res['threshold_note'])}</em>)."
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if res.get("onion_banner"):
        st.warning(f"⚠️ {res['onion_banner']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Scan Time",
        f"{res['wall_time_s']:.4f} s",
        help="Measured end-to-end with MPI_Wtime, including distributing work and gathering results.",
    )
    c2.metric("Qualifying Matches", t["match"], help="Candidates with exact SHA-256 or visual pHash similarity >= 60%.")
    c3.metric("Did Not Match", t["no_match"], help="Reachable candidates below the 60% similarity screening rule.")
    c4.metric("Unreachable Items", t["inaccessible"], help="Recorded separately from non-matches when a source is offline or blocked.")

    tm = res.get("timing")
    if tm:
        st.caption(
            f"Timing split — Local files (CPU): `{tm['max_local_compute_s']:.4f} s` (`{tm['local_items_processed']}` items) · "
            f"Live/Onion URLs (network I/O in RAM): `{tm['max_remote_io_s']:.4f} s` (`{tm['remote_url_items_processed']}` URLs)"
        )

    st.markdown("#### Source Availability & Match Breakdown")
    _render_source_badge_table(res)

    det = res.get("detection")
    if det:
        st.markdown("#### Deepfake Assessment on Qualifying Matches")
        dev_badge = status_badge("CUDA GPU", "ok") if det.get("is_cuda") else status_badge("CPU FALLBACK", "warning")
        st.markdown(
            f'<div class="dg-card">'
            f'<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.5rem;">'
            f"<div><strong>Model:</strong> <code>{html.escape(str(det['model_name']))}</code> &nbsp; "
            f"<strong>Threshold:</strong> <code>{det['threshold']:.0f}%</code> (±{det['uncertain_band']:.0f}% uncertain band)</div>"
            f"<div>{dev_badge}</div>"
            f"</div>"
            f'<div style="font-size:0.86rem;margin-top:0.35rem;">'
            f"<strong>Important:</strong> {html.escape(str(det['disclaimer']))}"
            + (f" <em>({html.escape(str(det['banner']))})</em>" if det.get("banner") else "")
            + "</div></div>",
            unsafe_allow_html=True,
        )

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
            st.dataframe(
                qualifying_rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "match_similarity_pct": st.column_config.NumberColumn(
                        "Visual Match (%)",
                        format="%.2f%%",
                        help="pHash similarity: 100 * (1 - HammingDistance / 64). 60% is a screening rule, not proof of identity.",
                    ),
                    "deepfake_likelihood_pct": st.column_config.NumberColumn(
                        "Deepfake Score (%)",
                        format="%.2f%%",
                        help="Classifier model probability (0-100%), not the percentage of edited pixels.",
                    ),
                },
            )
        else:
            st.caption("No candidates crossed the 60% match threshold, so 0 images needed deepfake scoring.")

    ev = res.get("evaluation")
    with st.expander("Technical Details: Per-Rank MPI Work, Accuracy vs Ground Truth & Full Table", expanded=False):
        st.write("**Work handled by each MPI rank**")
        st.dataframe(res["per_rank"], width="stretch", hide_index=True)

        st.write("**Accuracy against `ground_truth.json` (SIMULATED test cases)**")
        if ev is None:
            st.caption("Ground-truth evaluation applies only to the two seeded synthetic test queries.")
        else:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("True Positives", ev["tp"])
            e2.metric("False Positives", ev["fp"])
            e3.metric("False Negatives", ev["fn"])
            e4.metric("True Negatives", ev["tn"])
            if ev["false_positives"]:
                st.write(f"False positives: `{', '.join(ev['false_positives'])}`")
            if ev["false_negatives"]:
                st.write(f"False negatives: `{', '.join(ev['false_negatives'])}`")
            if ev["true_matches_in_inaccessible_sources"]:
                st.write(
                    "True matches inside unreachable sources: "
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
        st.write("**All checked candidates**")
        st.dataframe([{k: r.get(k) for k in cols} for r in res["results"]], width="stretch", hide_index=True)


def _render_reverse_image_controls(qinfo: dict, key_prefix: str) -> tuple[bool, bool, bool]:
    """Render OFF-by-default reverse-image controls; return (enabled, marked_public_test, consent)."""
    provider_name, api_key = resolve_reverse_image_provider()
    use_rev = st.checkbox(
        f"`{REVERSE_IMAGE_LABEL}` (OFF by default)",
        value=False,
        key=f"{key_prefix}_rev",
        help="Optional external reverse-image search. Strictly disabled for private vault photos.",
    )
    key_status = f"provider=`{provider_name}`" if api_key else "no API key configured -> reports `inaccessible`"
    st.caption(f"Default: **OFF** ({key_status})")
    if not use_rev:
        return False, False, False

    if qinfo["vault_image_id"] is not None and not qinfo["is_public_test_image"]:
        st.error(
            "Blocked: this Vault photo is PRIVATE and lacks the `'test image, safe to share publicly'` mark. "
            "Open **1 · Vault** if you want to mark a non-sensitive test image."
        )
        return True, False, False

    marked_public = st.checkbox(
        "Confirm: this is a 'test image, safe to share publicly' (never upload private personal photos)",
        value=False,
        key=f"{key_prefix}_rev_mark",
    )
    consent = st.checkbox(
        "I consent to uploading this public test image to the configured reverse-image provider",
        value=False,
        key=f"{key_prefix}_rev_consent",
    )
    return True, marked_public, consent


def render_scan_section(user: dict) -> None:
    from deepguard.search_mpi import ScanSelectionError, evaluate, load_sources, run_search, select_candidates

    step_card(
        "B",
        "Configure & Run Parallel Search + Deepfake Check",
        "Pick a reference photo, choose General Scan (all 4 simulated sources offline) or Custom Scan "
        "(pick specific simulated, live public, authorized website, or self-hosted onion sources), and click Run scan.",
        badge_html=status_badge("60% Screening Rule", "neutral"),
    )
    sources = load_sources()
    if not sources:
        st.info("No demo collection found yet. Click **Seed demo data** above first.")
        return

    qinfo = get_query(user)
    query_fp = qinfo["fp"]
    if qinfo["raw"]:
        q_col1, q_col2 = st.columns([1, 3.2], vertical_alignment="center")
        with q_col1:
            st.image(qinfo["raw"], caption=f"Query: {qinfo['label']}", width=145)
        with q_col2:
            if query_fp:
                st.markdown(
                    f"**Selected Reference Photo:** `{qinfo['label']}`  \n"
                    f"- **Exact Seal (`SHA-256`):** `{query_fp['sha256'][:24]}...`  \n"
                    f"- **Visual Fingerprint (`64-bit pHash`):** `{query_fp['phash64']}`",
                )

    mode = st.radio(
        "Scan scope",
        ("General Scan (all 4 SIMULATED categories)", "Custom Scan (pick categories, live APIs, or Onion Lab)"),
        horizontal=True,
    )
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
        with st.expander("Optional Live Sources for General Scan (OFF by default — offline demo works without these)", expanded=False):
            g1, g2, g3 = st.columns(3)
            with g1:
                use_openverse = st.checkbox(f"`{OPENVERSE_LABEL}`", value=False, key="gen_ov")
                st.caption("Sends keywords only; thumbnails stay in RAM.")
                if use_openverse:
                    openverse_kw = st.text_input("Openverse keywords", value=openverse_kw, key="gen_ov_kw")
                    openverse_limit = int(st.number_input("Max Openverse (<=30)", 1, 30, 10, key="gen_ov_lim"))
            with g2:
                use_wikimedia = st.checkbox(f"`{WIKIMEDIA_LABEL}`", value=False, key="gen_wm")
                st.caption("Sends keywords only; Commons thumbnails in RAM.")
                if use_wikimedia:
                    wikimedia_kw = st.text_input("Wikimedia keywords", value=wikimedia_kw, key="gen_wm_kw")
                    wikimedia_limit = int(st.number_input("Max Wikimedia (<=30)", 1, 30, 10, key="gen_wm_lim"))
            with g3:
                use_reverse, rev_marked_public, rev_consent = _render_reverse_image_controls(qinfo, "gen")
    else:
        st.markdown("**1. SIMULATED Offline Collections**")
        cats = st.multiselect("Pick SIMULATED categories", CATEGORIES)
        by_rel = {f"{s['rel']} — {s['source_ref']} [SIMULATED]": s["rel"] for s in sources}
        files = [by_rel[x] for x in st.multiselect("Or pick individual SIMULATED files", list(by_rel))]

        st.markdown("**2. Optional Live & Self-Hosted Onion Sources**")
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            use_openverse = st.checkbox(f"`{OPENVERSE_LABEL}`", value=False, key="cust_ov")
            st.caption("Keywords only (`api.openverse.org`); thumbnails in RAM.")
            if use_openverse:
                openverse_kw = st.text_input("Openverse keywords", value=openverse_kw, key="cust_ov_kw")
                openverse_limit = int(st.number_input("Page size (<=30)", 1, 30, 10, key="cust_ov_lim"))

        with r1c2:
            use_wikimedia = st.checkbox(f"`{WIKIMEDIA_LABEL}`", value=False, key="cust_wm")
            st.caption("Keywords only (`commons.wikimedia.org`); thumbnails in RAM.")
            if use_wikimedia:
                wikimedia_kw = st.text_input("Wikimedia keywords", value=wikimedia_kw, key="cust_wm_kw")
                wikimedia_limit = int(st.number_input("Max results (<=30)", 1, 30, 10, key="cust_wm_lim"))

        with r1c3:
            use_reverse, rev_marked_public, rev_consent = _render_reverse_image_controls(qinfo, "cust")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            use_auth_url = st.checkbox(f"`{AUTHORIZED_URL_LABEL}`", value=False, key="cust_au")
            st.caption("Scans same-domain `<img>` tags on pages you own/are authorized to test (DNS SSRF & robots.txt guarded).")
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
            st.markdown(
                f"Lab status: {status_badge(onion_snap['status'], onion_snap['status'])} "
                f"<span style='font-size:0.82rem;'>(mode: <code>{html.escape(str(onion_snap['mode']))}</code>)</span>",
                unsafe_allow_html=True,
            )
            if onion_snap.get("banner"):
                st.warning(onion_snap["banner"])
            with st.expander("Manage self-hosted Onion Lab (127.0.0.1 loopback only)", expanded=False):
                st.caption("Starts 2 local 127.0.0.1 synthetic servers (never starts Tor on Windows laptop; never crawls third-party onion sites).")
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

    col_inacc, col_thresh, col_mpi = st.columns([1.2, 1.2, 1.0])
    with col_inacc:
        inacc_opts = ["(none)", *CATEGORIES, *[s["rel"] for s in sources]]
        inacc = st.selectbox(
            "Simulate an unreachable source (demo)",
            inacc_opts,
            help="Marks a source offline so you can see how DeepGuard separates 'unreachable' sources from 'no match'.",
        )
        inaccessible = [] if inacc == "(none)" else [inacc]
    with col_thresh:
        det_threshold = float(
            st.slider(
                "Deepfake alert cutoff (%)",
                min_value=10,
                max_value=90,
                value=50,
                step=5,
                help="Threshold (default 50%, ±10% uncertain band) separating 'likely genuine', 'uncertain', and 'likely manipulated'.",
            )
        )
    with col_mpi:
        launcher = mpi_launcher()
        if launcher:
            n_ranks = int(
                st.number_input(
                    "Parallel MPI worker ranks",
                    1,
                    8,
                    2,
                    help="MPI rank: an independent worker process that hashes and compares its own share of candidate images in parallel.",
                )
            )
        else:
            n_ranks = 1
            st.text_input(
                "Parallel MPI worker ranks",
                value="1 rank (in-process)",
                disabled=True,
                help="MPI rank: an independent parallel worker. On this laptop without mpirun, the exact same code runs safely in 1 process.",
            )

    has_external_tick = use_openverse or use_wikimedia or use_reverse or use_auth_url or use_onion_lab
    if mode.startswith("Custom") and not cats and not files and not has_external_tick:
        st.error("Custom scan: pick at least one SIMULATED category/file or tick a live/onion source above.")
        return

    local_preview = (
        sources
        if mode.startswith("General")
        else [s for s in sources if s["source_category"] in cats or s["rel"] in files]
    )
    scope_badges = []
    if local_preview:
        scope_badges.append(status_badge(f"{len(local_preview)} SIMULATED files", "simulated"))
    if use_openverse:
        scope_badges.append(source_label_badge(OPENVERSE_LABEL))
    if use_wikimedia:
        scope_badges.append(source_label_badge(WIKIMEDIA_LABEL))
    if use_reverse:
        scope_badges.append(source_label_badge(REVERSE_IMAGE_LABEL))
    if use_auth_url:
        scope_badges.append(source_label_badge(AUTHORIZED_URL_LABEL))
    if use_onion_lab:
        scope_badges.append(source_label_badge(TOR_SOURCE_LABEL))
    if inaccessible:
        scope_badges.append(status_badge(f"Demo unreachable: {inaccessible[0]}", "inaccessible"))

    st.markdown(f"**Active scan scope:** {' '.join(scope_badges)}", unsafe_allow_html=True)

    stepper_placeholder = st.empty()

    if st.button("Run scan", type="primary", disabled=query_fp is None):
        # Stage 1: Fingerprint query & discover candidate lists
        stepper_placeholder.markdown(render_scan_stepper_html(1), unsafe_allow_html=True)

        extra_candidates: list[dict] = []
        source_status_rows: list[dict] = []
        onion_banner: str | None = None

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
                stepper_placeholder.empty()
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

        if use_auth_url:
            raw_urls = [u.strip() for line in auth_urls_text.splitlines() for u in line.split(",") if u.strip()]
            if not raw_urls:
                stepper_placeholder.empty()
                st.error(f"{AUTHORIZED_URL_LABEL}: enter at least one http/https URL.")
                return
            try:
                disc_au = discover_authorized_url_candidates(
                    raw_urls,
                    authorized_confirmed=auth_confirmed,
                    user=user["username"],
                )
            except AuthorizationRequiredError as exc:
                stepper_placeholder.empty()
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
            stepper_placeholder.empty()
            st.error(str(exc))
            return

        # Stage 2: Split work across MPI ranks
        stepper_placeholder.markdown(render_scan_stepper_html(2), unsafe_allow_html=True)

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
                stepper_placeholder.markdown(render_scan_stepper_html(3), unsafe_allow_html=True)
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
                res = run_via_subprocess(launcher, int(n_ranks), args)
                stepper_placeholder.markdown(render_scan_stepper_html(4), unsafe_allow_html=True)
            else:
                stepper_placeholder.markdown(render_scan_stepper_html(3), unsafe_allow_html=True)
                bar = st.progress(0.0, text="Comparing candidate fingerprints...")

                def _on_prog(i: int, total_n: int) -> None:
                    bar.progress(i / max(total_n, 1), text=f"Compared {i} of {total_n} candidates")
                    if i == total_n:
                        stepper_placeholder.markdown(render_scan_stepper_html(4), unsafe_allow_html=True)

                res = run_search(
                    query_fp,
                    scan_selected,
                    CORPORA_DIR,
                    inaccessible,
                    progress=_on_prog,
                )
                bar.empty()
                res["evaluation"] = evaluate(res)
                res["execution"] = "in-process, 1 rank"
        except Exception as exc:
            append_event(user["username"], "scan_finish", {"scan_id": scan_id, "status": "error"})
            stepper_placeholder.empty()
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

        # Stage 5: Deepfake check
        stepper_placeholder.markdown(render_scan_stepper_html(5), unsafe_allow_html=True)
        run_detection_on_matches(user, scan_id, res, det_threshold)
        stepper_placeholder.markdown(render_scan_stepper_html(5, completed=True), unsafe_allow_html=True)
        st.session_state["last_scan"] = res

    elif "last_scan" in st.session_state:
        stepper_placeholder.markdown(render_scan_stepper_html(5, completed=True), unsafe_allow_html=True)

    if "last_scan" in st.session_state:
        render_result(st.session_state["last_scan"])


def main() -> None:
    init_db()
    inject_theme("scan")
    render_environment_banners()

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "3 · Parallel Scan & Deepfake Check",
        "Find visual look-alikes across simulated and live collections, then score matches with our deepfake model.",
        badge_text="STAGE 3 OF 4 · SEARCH & DETECT",
    )
    explainer(
        "What this page does",
        "Splits candidate images across worker processes to find exact copies or visual look-alikes (60%+ visual "
        "similarity), then sends any matches to the deepfake classifier. Offline SIMULATED sources run by default; "
        "public or authorized live sources are optional.",
        next_page="pages/4_Results_Report.py",
        next_label="Next step: 4 · Results →",
    )

    render_seed_section()
    st.write("")
    render_scan_section(user)


if __name__ == "__main__":
    main()
