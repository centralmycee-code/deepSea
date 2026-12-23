"""Page 4: Plain-language forensic results, signed evidence ZIP, and SIMULATED NCCIA report."""

from __future__ import annotations

import html
import uuid

import streamlit as st

from deepguard.audit import append_event
from deepguard.auth import render_auth_gate
from deepguard.corpora import CORPORA_DIR
from deepguard.db import init_db
from deepguard.detector_cuda import detect_images
from deepguard.forensics import (
    build_evidence_package,
    get_nccia_complaint_url,
    inspect_candidate_forensics,
    simulate_nccia_submission,
)
from deepguard.theme import (
    explainer,
    hero,
    inject_theme,
    source_label_badge,
    status_badge,
    step_card,
)
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — 4 · Results & NCCIA Report", page_icon="📦", layout="wide")

_FLAG_PLAIN_TEXT = {
    "missing_exif": "Camera metadata was stripped (common on social platforms or after manual scrubbing).",
    "editing_software_present": "File header names an image editor or recompression tool.",
    "modified_before_original": "Modified timestamp is earlier than original capture timestamp (clock/edit anomaly).",
    "collected_before_original_capture": "Collection time predates EXIF capture timestamp.",
    "missing_camera_model": "No camera make or model recorded.",
    "missing_exif_timestamps": "No capture timestamp recorded in EXIF.",
    "sha256_integrity_mismatch": "Stored SHA-256 seal does not match recomputed file bytes!",
    "unreadable_file": "Image bytes could not be read.",
    "corrupt_exif_or_image": "Corrupted EXIF header.",
}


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


def _plain_match_sentence(f: dict) -> str:
    sim = f.get("match_similarity_pct")
    sim_txt = f"{sim:.1f}%" if isinstance(sim, (int, float)) else "unknown"
    df_pct = f.get("deepfake_likelihood_pct")
    df_lbl = f.get("deepfake_label") or "unscored"

    if f.get("exact_sha256_match"):
        first = f"This image is an exact byte-for-byte copy ({sim_txt} similar) of your reference photo."
    else:
        first = f"This image is {sim_txt} similar to your photo."

    if isinstance(df_pct, (int, float)):
        second = f"The model rates it {df_pct:.1f}% {df_lbl}. This is a model output, not proof."
    else:
        second = "No deepfake score was run on this non-matching preview item."

    return f"{first} {second}"


def main() -> None:
    init_db()
    inject_theme("results")
    render_environment_banners()

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "4 · Forensic Results, Evidence ZIP & NCCIA Report",
        "Plain-English findings for every match, camera/editor metadata checks, and a user-reviewed simulated report.",
        badge_text="STAGE 4 OF 4 · PROVE & REPORT",
    )
    explainer(
        "What this page does",
        "Translates each matched image into a plain-language summary, verifies its SHA-256 integrity seal, "
        "checks hidden EXIF metadata (keeping GPS coordinates hidden by default), and packs your chosen "
        "evidence into a verifiable ZIP file for a strictly SIMULATED NCCIA report.",
        next_page="pages/2_Audit.py",
        next_label="Verify on 2 · Audit →",
    )

    # Concise, readable spec-required disclaimers in one clean card
    st.markdown(
        '<div class="dg-card">'
        f"{status_badge('Important Disclaimers', 'warning')} &nbsp; "
        "<strong>Model score:</strong> 0–100% likelihood is a model output, not % of edited pixels and not proof. · "
        "<strong>60% match cutoff:</strong> project screening rule, not an identity match. · "
        "<strong>Metadata:</strong> EXIF can be stripped or forged and cannot prove uploader identity or location."
        "</div>",
        unsafe_allow_html=True,
    )

    scan = st.session_state.get("last_scan")
    if scan is None:
        st.info("No scan results in this session yet. Run a custom scan on 3 · Scan or load the demo scan below.")
        if st.button("Load Seeded Query A Scan & Assessment (SIMULATED)", type="primary"):
            st.session_state["last_scan"] = _quick_default_scan(user)
            st.rerun()
        return

    det = scan.get("detection") or {}
    if det.get("banner"):
        st.caption(f"Compute note: {det['banner']} · Active model: `{det.get('model_name')}`")

    qualifying = [r for r in scan["results"] if r.get("qualifies") and r.get("status") == "match"]
    col_gps, col_extra = st.columns(2)
    with col_gps:
        authorized_gps = st.checkbox(
            "Authorized evidence handling — reveal synthetic GPS coordinates (SIMULATED data only)",
            value=False,
            help="Privacy rule: DeepGuard reports only whether a GPS tag is present and hides coordinates unless explicitly authorized.",
        )
    with col_extra:
        include_gps_demo = st.checkbox(
            "Also preview deep_web/case4_genuine.jpg (demonstrates synthetic GPS tag redaction)",
            value=False,
            help="Adds the seeded genuine test image (which carries synthetic GPS coordinates) to the forensic cards below.",
        )

    preview_candidates = list(qualifying)
    if include_gps_demo:
        extra = next((r for r in scan["results"] if r["rel"] == "deep_web/case4_genuine.jpg"), None)
        if extra and all(c["rel"] != extra["rel"] for c in preview_candidates):
            preview_candidates.append(extra)

    if not preview_candidates:
        st.info("Your last scan had 0 qualifying matches. Run a scan with matches on 3 · Scan first.")
        return

    forensic_rows = [
        inspect_candidate_forensics(c, corpora_dir=CORPORA_DIR, include_raw_gps=authorized_gps)
        for c in preview_candidates
    ]

    step_card(
        "1",
        f"Plain-Language Match & Metadata Findings ({len(forensic_rows)} {'item' if len(forensic_rows) == 1 else 'items'})",
        "Each card explains how closely the candidate matches your photo, what the deepfake model scored, "
        "whether the file's SHA-256 seal is intact, and whether camera metadata looks clean or edited.",
        badge_html=status_badge("Forensic Review", "ok"),
    )

    for f in forensic_rows:
        sentence = _plain_match_sentence(f)
        src_pill = source_label_badge(f["source_label"])
        int_pill = status_badge("SHA-256 VERIFIED", "ok") if f["integrity_ok"] else status_badge("SEAL MISMATCH", "error")
        lbl = str(f.get("deepfake_label") or "")
        df_kind = "error" if "manipulated" in lbl else ("warning" if "uncertain" in lbl else "ok")
        df_pill = status_badge(lbl, df_kind) if lbl else ""
        gps_pill = (
            status_badge(f"GPS: {f['gps_display']}", "warning")
            if f["gps_present"]
            else status_badge("GPS: not present", "neutral")
        )

        flag_notes = [_FLAG_PLAIN_TEXT.get(fl, fl) for fl in f["flags"]]
        flag_line = " · ".join(flag_notes) if flag_notes else "No metadata anomalies flagged."

        st.markdown(
            f'<div class="dg-card">'
            f'<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.45rem;margin-bottom:0.45rem;">'
            f"<div><strong><code>{html.escape(str(f['candidate_id']))}</code></strong> &nbsp; "
            f"<span style='font-size:0.84rem;'>({html.escape(str(f['source_category']))} · "
            f"<code>{html.escape(str(f['source_ref']))}</code>)</span></div>"
            f"<div>{src_pill} {int_pill} {df_pill} {gps_pill}</div>"
            f"</div>"
            f'<p style="font-size:1.02rem;font-weight:700;margin:0.2rem 0 0.45rem 0;color:#2D0000;">'
            f"{html.escape(sentence)}</p>"
            f'<div style="font-size:0.86rem;color:#2D0000;">'
            f"<strong>Camera / Software:</strong> {html.escape(f['exif']['camera_model'] or 'none')} / "
            f"{html.escape(f['exif']['editing_software'] or 'none')} &nbsp;·&nbsp; "
            f"<strong>Captured:</strong> {html.escape(f['exif']['datetime_original'] or 'not recorded')} &nbsp;·&nbsp; "
            f"<strong>Collected:</strong> {html.escape(str(f['collected_at'] or '—'))}<br/>"
            f"<strong>Metadata check:</strong> {html.escape(flag_line)}"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    with st.expander("View Tabular Forensic Summary & Full SHA-256 Seals", expanded=False):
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
                "gps_present": f["gps_present"],
                "gps_coordinates": f["gps_display"],
                "forensic_flags": f["flag_summary"],
                "sha256": f["recomputed_sha256"],
            }
            for f in forensic_rows
        ]
        st.dataframe(dashboard_table, width="stretch", hide_index=True)

    st.write("")
    step_card(
        "2",
        "Build Tamper-Evident Evidence Package (.zip)",
        "Bundles the matched candidate images, source URLs, EXIF forensics, model limitations, hash-linked "
        "audit ledger (with zero private vault photos), and a per-file SHA-256 manifest.",
        badge_html=status_badge("Local In-Memory ZIP", "ok"),
    )
    selectable_ids = [c["rel"] for c in qualifying]
    chosen_ids = st.multiselect(
        "Select qualifying matches to package",
        options=selectable_ids,
        default=selectable_ids,
        help="Only these matched items are placed inside the ZIP archive; your private encrypted vault photos are never exported.",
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
            f"Evidence package `{summary['package_id']}` ready (`{summary['zip_size_bytes']:,} bytes`, "
            f"ZIP SHA-256: `{summary['package_sha256'][:24]}...`)."
        )
        st.dataframe(
            summary["manifest"]["files"],
            width="stretch",
            hide_index=True,
            column_config={
                "path": st.column_config.TextColumn("File inside ZIP"),
                "size_bytes": st.column_config.NumberColumn("Size (bytes)"),
                "sha256": st.column_config.TextColumn(
                    "SHA-256 Integrity Seal",
                    help="Exact digest of this file inside manifest.json so an investigator can verify nothing was altered.",
                ),
            },
        )

        c_dl, c_rep = st.columns(2)
        with c_dl:
            st.download_button(
                label="Download Evidence Package (.zip)",
                data=pkg_bundle["zip_bytes"],
                file_name=f"deepguard_evidence_{summary['package_id'][:8]}.zip",
                mime="application/zip",
            )
        with c_rep:
            if st.button("Report to NCCIA", type="primary"):
                st.session_state["nccia_review_open"] = True

    if pkg_bundle and st.session_state.get("nccia_review_open"):
        summary = pkg_bundle["summary"]
        manifest = summary["manifest"]
        nccia_url, is_placeholder = get_nccia_complaint_url()

        st.write("")
        step_card(
            "3",
            "Review & Confirm SIMULATED NCCIA Report",
            "Check every file included in your evidence package below. Nothing is ever sent over the internet—"
            "confirming records a SIMULATED submission receipt in your local audit chain.",
            badge_html=status_badge("SIMULATED · No Network Upload", "simulated"),
        )

        st.markdown(
            f"- **Package ID:** `{summary['package_id']}` · **Archive Seal (`SHA-256`):** `{summary['package_sha256']}`\n"
            f"- **Matched Images Included:** `{summary['candidate_count']}` (no private vault blobs or vault filenames in `audit_ledger.json`)\n"
            f"- **Raw Synthetic GPS Coordinates:** `{'Included (authorized toggle ON)' if summary['raw_gps_included'] else 'Redacted (hidden by default)'}`\n"
            f"- **Audit Chain Verification:** `{'VERIFIED OK' if manifest['audit_chain_ok'] else 'BROKEN'}`"
        )

        st.dataframe(manifest["files"], width="stretch", hide_index=True)

        st.markdown(f"**Official NCCIA (Pakistan) Complaint Portal Link:** [{nccia_url}]({nccia_url})")
        if is_placeholder:
            st.caption(
                "Configured URL placeholder (`NCCIA_COMPLAINT_URL` / `DEEPGUARD_NCCIA_URL`) — "
                "TODO: verify official NCCIA complaint portal URL before final live demonstration."
            )

        consent = st.checkbox(
            "I have reviewed every packaged file and limitation note above and consent to recording a "
            "SIMULATED NCCIA submission locally (zero external transmission).",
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
            st.markdown(
                f'<div class="dg-reg-ok">'
                f"{status_badge('SIMULATED', 'simulated')} "
                f"<span>Receipt <code>{html.escape(receipt['receipt_id'])}</code> logged at "
                f"<code>{html.escape(receipt['submitted_at_utc'])}</code> "
                f"(<code>transmitted_over_network=False</code>). Audit event <code>report</code> appended.</span>"
                f"</div>",
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
