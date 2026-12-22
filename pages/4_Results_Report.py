"""Page 4: Metadata Forensics Dashboard, Evidence Package Builder & SIMULATED NCCIA Reporting."""

from __future__ import annotations

import uuid

import streamlit as st

from deepguard.audit import append_event
from deepguard.auth import render_auth_gate
from deepguard.corpora import CORPORA_DIR
from deepguard.db import init_db
from deepguard.detector_cuda import SCORE_DISCLAIMER, detect_images
from deepguard.forensics import (
    METADATA_LIMITATION_NOTE,
    build_evidence_package,
    get_nccia_complaint_url,
    inspect_candidate_forensics,
    simulate_nccia_submission,
)
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — Forensics & NCCIA Report", page_icon="📦", layout="wide")


def _quick_default_scan(user: dict) -> dict:
    """Run a quick scan + detection on Seeded Query A if user opens Page 4 directly."""
    from deepguard.search_mpi import evaluate, fingerprint_bytes, load_sources, run_search
    from deepguard.seeder import seed_demo

    if not (CORPORA_DIR / "ground_truth.json").exists():
        seed_demo()
    qraw = (CORPORA_DIR / "query" / "query.png").read_bytes()
    qfp = fingerprint_bytes(qraw)
    sources = load_sources(CORPORA_DIR)
    scan_id = str(uuid.uuid4())
    append_event(
        user["username"],
        "scan_start",
        {"scan_id": scan_id, "mode": "general", "query_sha256": qfp["sha256"], "n_sources": len(sources), "ranks": 1},
    )
    res = run_search(qfp, sources, CORPORA_DIR)
    res["evaluation"] = evaluate(res, CORPORA_DIR)
    res["execution"] = "in-process, 1 rank"
    res["scan_id"] = scan_id
    t = res["summary"]["total"]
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
        },
    )

    qualifying = [r for r in res["results"] if r.get("qualifies") and r.get("status") == "match"]
    det_inputs = [{"id": r["rel"], "bytes": (CORPORA_DIR / r["rel"]).read_bytes()} for r in qualifying]
    det_out = detect_images(det_inputs, threshold=50.0)
    by_id = {d["id"]: d for d in det_out["results"]}
    for r in res["results"]:
        d = by_id.get(r["rel"])
        if d:
            r["deepfake_likelihood_pct"] = d["likelihood_pct"]
            r["deepfake_label"] = d["label"]
            r["detector_model"] = d["model_name"]
            r["detector_device"] = d["device"].upper()
    res["detection"] = {
        "device": det_out["device"],
        "is_cuda": det_out["is_cuda"],
        "backend": det_out["backend"],
        "model_name": det_out["model_name"],
        "threshold": det_out["threshold"],
        "banner": det_out["banner"],
        "disclaimer": det_out["disclaimer"],
    }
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
        },
    )
    return res


def main() -> None:
    init_db()
    render_environment_banners()
    st.header("Results Forensics, Evidence Package & NCCIA Report (SIMULATED)")

    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to inspect forensic results and build an evidence package.")
        return

    st.warning(f"⚠️ **{METADATA_LIMITATION_NOTE}**")
    st.info(f"ℹ️ **{SCORE_DISCLAIMER}** All corpus sources and reporting steps are **SIMULATED**.")

    scan = st.session_state.get("last_scan")
    if scan is None:
        st.info("No active scan in this session yet. Run a scan on **3_Scan** or run the seeded demo scan below.")
        if st.button("Load Seeded Query A Scan & Assessment (SIMULATED)", type="primary"):
            st.session_state["last_scan"] = _quick_default_scan(user)
            st.rerun()
        return

    det = scan.get("detection") or {}
    if det.get("banner"):
        st.warning(f"⚠️ {det['banner']}")

    qualifying = [r for r in scan["results"] if r.get("qualifies") and r.get("status") == "match"]
    col_gps, col_extra = st.columns(2)
    with col_gps:
        authorized_gps = st.checkbox(
            "Authorized evidence handling — reveal synthetic GPS coordinates (SIMULATED data only)",
            value=False,
        )
    with col_extra:
        include_gps_demo = st.checkbox(
            "Also preview deep_web/case4_genuine.jpg in forensics table (demos synthetic GPS tag)",
            value=False,
        )

    preview_candidates = list(qualifying)
    if include_gps_demo:
        extra = next((r for r in scan["results"] if r["rel"] == "deep_web/case4_genuine.jpg"), None)
        if extra and all(c["rel"] != extra["rel"] for c in preview_candidates):
            preview_candidates.append(extra)

    if not preview_candidates:
        st.info("Current scan produced 0 qualifying matches. Run a scan with matches on **3_Scan** first.")
        return

    forensic_rows = [
        inspect_candidate_forensics(c, corpora_dir=CORPORA_DIR, include_raw_gps=authorized_gps)
        for c in preview_candidates
    ]

    st.subheader("1. Results & Metadata Forensics Dashboard (SIMULATED sources)")
    dashboard_table = [
        {
            "source_label": f["source_label"],
            "candidate_id": f["candidate_id"],
            "source_category": f["source_category"],
            "source_ref": f["source_ref"],
            "match_similarity_pct": f["match_similarity_pct"],
            "deepfake_likelihood_pct": f["deepfake_likelihood_pct"],
            "deepfake_label": f["deepfake_label"],
            "detector_device": f["detector_device"],
            "integrity_status": f["integrity_status"],
            "camera_model": f["exif"]["camera_model"] or "—",
            "editing_software": f["exif"]["editing_software"] or "—",
            "exif_original_ts": f["exif"]["datetime_original"] or "—",
            "collected_at": f["collected_at"],
            "gps_present": f["gps_present"],
            "gps_coordinates": f["gps_display"],
            "forensic_flags": f["flag_summary"],
            "sha256": f["recomputed_sha256"],
        }
        for f in forensic_rows
    ]
    st.dataframe(dashboard_table, width="stretch", hide_index=True)

    with st.expander("Detailed EXIF & SHA-256 Integrity Verification per Item", expanded=False):
        for f in forensic_rows:
            st.markdown(
                f"**`{f['candidate_id']}`** (`SIMULATED` — `{f['source_category']}`: `{f['source_ref']}`)\n"
                f"- **Match Score / Deepfake Likelihood:** `{f['match_similarity_pct']}%` / "
                f"`{f['deepfake_likelihood_pct']}%` (`{f['deepfake_label']}`, model `{f['detector_model']}` on `{f['detector_device']}`)\n"
                f"- **Integrity Check:** `{f['integrity_status']}`  \n"
                f"  Stored SHA-256: `{f['stored_sha256']}`  \n"
                f"  Recomputed SHA-256: `{f['recomputed_sha256']}`\n"
                f"- **EXIF:** Make=`{f['exif']['camera_make']}` | Model=`{f['exif']['camera_model']}` | "
                f"Software=`{f['exif']['editing_software']}` | Original=`{f['exif']['datetime_original']}` | "
                f"Modified=`{f['exif']['datetime_modified']}`\n"
                f"- **GPS Tag Present:** `{f['gps_present']}` (`{f['gps_display']}`)\n"
                f"- **Forensic Flags:** `{f['flag_summary']}`"
            )
            st.divider()

    st.subheader("2. Build Tamper-Evident Evidence Package (.zip)")
    selectable_ids = [c["rel"] for c in qualifying]
    chosen_ids = st.multiselect(
        "Qualifying matches to include in evidence package",
        options=selectable_ids,
        default=selectable_ids,
    )
    chosen_candidates = [c for c in qualifying if c["rel"] in chosen_ids]

    if st.button("Build evidence package", type="primary", disabled=not chosen_candidates):
        zip_bytes, pkg_summary = build_evidence_package(
            chosen_candidates,
            detection_meta=det,
            scan_id=scan.get("scan_id"),
            corpora_dir=CORPORA_DIR,
            include_raw_gps=authorized_gps,
        )
        st.session_state["evidence_pkg"] = {"zip_bytes": zip_bytes, "summary": pkg_summary}
        st.session_state["nccia_review_open"] = False
        st.session_state.pop("nccia_receipt", None)

    pkg_bundle = st.session_state.get("evidence_pkg")
    if pkg_bundle:
        summary = pkg_bundle["summary"]
        st.success(
            f"Built evidence package **`{summary['package_id']}`** "
            f"(`{summary['zip_size_bytes']} bytes`, ZIP SHA-256: `{summary['package_sha256']}`)."
        )
        st.write("**Package Manifest (`manifest.json` — per-file SHA-256)**")
        st.dataframe(summary["manifest"]["files"], width="stretch", hide_index=True)

        c_dl, c_rep = st.columns(2)
        with c_dl:
            st.download_button(
                label="Download Evidence Package (.zip)",
                data=pkg_bundle["zip_bytes"],
                file_name=f"deepguard_evidence_{summary['package_id'][:8]}.zip",
                mime="application/zip",
            )
        with c_rep:
            if st.button("Report to NCCIA"):
                st.session_state["nccia_review_open"] = True

    if pkg_bundle and st.session_state.get("nccia_review_open"):
        summary = pkg_bundle["summary"]
        manifest = summary["manifest"]
        nccia_url, is_placeholder = get_nccia_complaint_url()

        st.divider()
        st.subheader("3. User Review & Consent — Report to NCCIA (SIMULATED)")
        st.warning(
            "**SIMULATED SUBMISSION ONLY:** DeepGuard never transmits files or requests over the network. "
            "Review the exact contents of your evidence package below before confirming."
        )

        st.markdown(
            f"- **Package ID:** `{summary['package_id']}`\n"
            f"- **ZIP Archive SHA-256:** `{summary['package_sha256']}` (`{summary['zip_size_bytes']} bytes`)\n"
            f"- **Included Candidate Images:** `{summary['candidate_count']}` (`SIMULATED` corpus matches only; "
            f"no private vault blobs or vault filenames are included in `audit_ledger.json`)\n"
            f"- **Raw Synthetic GPS Included:** `{'Yes (authorized toggle enabled)' if summary['raw_gps_included'] else 'No (redacted by default)'}`\n"
            f"- **Audit Ledger Integrity (`verify_chain`):** `{'VERIFIED OK' if manifest['audit_chain_ok'] else 'BROKEN'}`"
        )

        st.write("**Exact files packaged in this ZIP:**")
        st.dataframe(manifest["files"], width="stretch", hide_index=True)

        st.markdown(f"**Official NCCIA (Pakistan) Complaint Channel:** [{nccia_url}]({nccia_url})")
        if is_placeholder:
            st.caption(
                "Note: URL is currently set to the configured placeholder (`NCCIA_COMPLAINT_URL` / "
                "`DEEPGUARD_NCCIA_URL`) — TODO: verify official NCCIA portal URL before live reference."
            )

        consent = st.checkbox(
            "I have reviewed every file, source reference, and limitation notice in this package and "
            "explicitly consent to recording a SIMULATED NCCIA submission (no external transmission).",
            key="nccia_explicit_consent",
        )
        if st.button("Confirm SIMULATED Submission to NCCIA", type="primary", disabled=not consent):
            receipt = simulate_nccia_submission(
                user=user["username"],
                package_summary=summary,
                consent_confirmed=consent,
            )
            st.session_state["nccia_receipt"] = receipt

        receipt = st.session_state.get("nccia_receipt")
        if receipt:
            st.success(
                f"**[SIMULATED]** Submission recorded locally — Receipt `{receipt['receipt_id']}` at "
                f"`{receipt['submitted_at_utc']}` (`transmitted_over_network={receipt['transmitted_over_network']}`). "
                "Audit event `report` appended to hash chain."
            )


if __name__ == "__main__":
    main()
