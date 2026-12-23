"""Page 4: Decluttered Results & NCCIA Report — 1 sentence/card, details in expander, bottom actions."""

from __future__ import annotations

import uuid

import streamlit as st

from deepguard.audit import append_event
from deepguard.auth import render_auth_gate
from deepguard.corpora import CORPORA_DIR
from deepguard.db import init_db
from deepguard.detector_cuda import detect_images
from deepguard.vault import MISSING_FERNET_KEY_MSG, VaultKeyMissingError, get_fernet, has_fernet_key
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

st.set_page_config(page_title="DeepGuard — Results", page_icon="📦", layout="wide")


def _quick_default_scan(user: dict) -> dict:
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
    res["execution"] = "1 rank (in-process)"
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


def _plain_sentence(f: dict) -> str:
    sim = f.get("match_similarity_pct")
    sim_txt = f"{sim:.1f}%" if isinstance(sim, (int, float)) else "—"
    df_pct = f.get("deepfake_likelihood_pct")
    df_lbl = f.get("deepfake_label") or "unscored"
    if isinstance(df_pct, (int, float)):
        return (
            f"This image is {sim_txt} similar to your photo; the model rates it "
            f"{df_pct:.1f}% {df_lbl} (model output, not proof of manipulation)."
        )
    if df_lbl in {"unavailable", "error", "unsupported/unreadable"}:
        return f"This image is {sim_txt} similar to your photo; deepfake score is {df_lbl}."
    return f"This image is {sim_txt} similar to your photo (non-matching metadata preview)."


def main() -> None:
    init_db()
    inject_theme("results")

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "Results & Report",
        "Review plain-language match findings, inspect metadata, and build a verifiable evidence package.",
    )

    scan = st.session_state.get("last_scan")
    if scan is None:
        if not has_fernet_key():
            st.error(MISSING_FERNET_KEY_MSG)
        if st.button("Load Seeded Demo Scan (SIMULATED)", type="primary"):
            try:
                get_fernet()
            except VaultKeyMissingError as exc:
                st.error(str(exc))
                return
            st.session_state["last_scan"] = _quick_default_scan(user)
            st.rerun()
        return

    det = scan.get("detection") or {}
    qualifying = [r for r in scan["results"] if r.get("qualifies") and r.get("status") == "match"]

    with st.expander("Forensic display options (GPS privacy toggle)", expanded=False):
        authorized_gps = st.checkbox(
            "Authorized evidence handling — reveal synthetic GPS coordinates (SIMULATED data only)",
            value=False,
        )
        include_gps_demo = st.checkbox(
            "Include deep_web/case4_genuine.jpg to preview synthetic GPS redaction",
            value=False,
        )

    preview_candidates = list(qualifying)
    if include_gps_demo:
        extra = next((r for r in scan["results"] if r["rel"] == "deep_web/case4_genuine.jpg"), None)
        if extra and all(c["rel"] != extra["rel"] for c in preview_candidates):
            preview_candidates.append(extra)

    if not preview_candidates:
        st.caption("0 qualifying matches in the current scan. Run a scan on 3_Scan first.")
        return

    forensic_rows = [
        inspect_candidate_forensics(c, corpora_dir=CORPORA_DIR, include_raw_gps=authorized_gps)
        for c in preview_candidates
    ]

    # One card per match with ONE plain sentence and ONE badge (SIMULATED or LIVE); details in expander
    for f in forensic_rows:
        step_card(
            f["candidate_id"],
            _plain_sentence(f),
            badge_html=source_label_badge(f["source_label"]),
        )
        with st.expander(f"Details & metadata — {f['candidate_id']}", expanded=False):
            st.caption("Metadata cannot establish uploader identity or physical location.")
            st.markdown(
                f"- **Source:** `{f['source_category']}` · `{f['source_ref']}` (collected `{f['collected_at']}`)\n"
                f"- **Integrity:** `{f['integrity_status']}` (`{f['recomputed_sha256']}`)\n"
                f"- **EXIF:** Model=`{f['exif']['camera_model'] or 'none'}` · "
                f"Software=`{f['exif']['editing_software'] or 'none'}` · "
                f"Original=`{f['exif']['datetime_original'] or 'none'}`\n"
                f"- **GPS present:** `{f['gps_present']}` (`{f['gps_display']}`)\n"
                f"- **Flags:** `{f['flag_summary']}`"
            )

    # Bottom action bar: Package & SIMULATED NCCIA Report
    with st.container(border=True):
        selectable_ids = [c["rel"] for c in qualifying]
        chosen_ids = st.multiselect(
            "Matches to include in evidence ZIP",
            options=selectable_ids,
            default=selectable_ids,
        )
        chosen_candidates = [c for c in qualifying if c["rel"] in chosen_ids]

        b1, b2, b3 = st.columns([1.2, 1.3, 1.2])
        with b1:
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
        with b2:
            if pkg_bundle:
                st.download_button(
                    label="Download Evidence ZIP",
                    data=pkg_bundle["zip_bytes"],
                    file_name=f"deepguard_evidence_{pkg_bundle['summary']['package_id'][:8]}.zip",
                    mime="application/zip",
                )
        with b3:
            if pkg_bundle and st.button("Report to NCCIA"):
                st.session_state["nccia_review_open"] = True

        if pkg_bundle:
            summary = pkg_bundle["summary"]
            with st.expander(f"Package manifest ({len(summary['manifest']['files'])} files, SHA-256 `{summary['package_sha256'][:16]}...`)", expanded=False):
                st.dataframe(summary["manifest"]["files"], use_container_width=True, hide_index=True)

        if pkg_bundle and st.session_state.get("nccia_review_open"):
            summary = pkg_bundle["summary"]
            nccia_url, is_placeholder = get_nccia_complaint_url()
            st.divider()
            st.markdown(
                f"**Review Package `{summary['package_id'][:8]}`** "
                f"{status_badge('SIMULATED', 'simulated')} — "
                "SIMULATED submission only; nothing is transmitted over the network.",
                unsafe_allow_html=True,
            )
            st.dataframe(summary["manifest"]["files"], use_container_width=True, hide_index=True)
            st.markdown(
                f"Official NCCIA Portal: [{nccia_url}]({nccia_url})"
                + (" *(placeholder — TODO: verify official URL)*" if is_placeholder else "")
            )
            consent = st.checkbox(
                "I reviewed the package contents and consent to recording a SIMULATED NCCIA report.",
                key="nccia_explicit_consent",
            )
            if st.button("Confirm SIMULATED Submission", type="primary", disabled=not consent):
                st.session_state["nccia_receipt"] = simulate_nccia_submission(
                    user=user["username"],
                    package_summary=summary,
                    consent_confirmed=consent,
                )
            receipt = st.session_state.get("nccia_receipt")
            if receipt:
                st.success(f"[SIMULATED] Recorded receipt `{receipt['receipt_id']}` (no network transmission).")

    explainer(
        "The ZIP archive packs only the selected matched images, source URLs, EXIF checks, model limitation "
        "notes, the hash-linked audit ledger (IDs and hashes only — zero private vault images), and a per-file "
        "SHA-256 `manifest.json`."
    )
    explainer(
        "Deepfake scores (0–100%) are model probabilities, not manipulated-pixel percentages or proof of forgery. "
        "EXIF metadata can be stripped or forged and cannot establish uploader identity or location. NCCIA "
        "submission in DeepGuard is strictly local and SIMULATED."
        + (f" ({det['banner']})" if det.get("banner") else ""),
        title="Limitations",
    )


if __name__ == "__main__":
    main()
