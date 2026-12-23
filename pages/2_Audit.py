"""Page 2: Tamper-evident hash-chained audit log with plain-language guidance."""

from __future__ import annotations

import copy
import json

import streamlit as st

from deepguard.audit import compute_record_hash, list_records, verify_chain, verify_records
from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import explainer, hero, inject_theme, status_badge, step_card
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — 2 · Audit Chain", page_icon="🧾", layout="wide")


def _show_result(res: dict, label: str) -> None:
    if res["ok"]:
        badge = status_badge("CHAIN INTACT", "ok")
        st.markdown(
            f'<div class="dg-card">{badge} &nbsp; <strong>{label}:</strong> '
            f"All <strong>{res['checked']}</strong> linked records verified cleanly from GENESIS to latest.</div>",
            unsafe_allow_html=True,
        )
        st.success(f"{label}: chain OK — {res['checked']} records verified.")
    else:
        badge = status_badge(f"BROKEN AT ID {res['broken_id']}", "error")
        st.markdown(
            f'<div class="dg-card">{badge} &nbsp; <strong>{label}:</strong> '
            f"Tampering detected at record <strong>#{res['broken_id']}</strong> ({res['reason']}).</div>",
            unsafe_allow_html=True,
        )
        st.error(f"{label}: chain BROKEN at record id **{res['broken_id']}** — {res['reason']}.")
        st.code(f"expected seal: {res['expected']}\nfound seal:    {res['found']}", language="text")


def main() -> None:
    init_db()
    inject_theme("audit")
    render_environment_banners()

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "2 · Tamper-Evident Audit Chain",
        "Every security action is chained to the previous entry with SHA-256—no photos or filenames are ever stored here.",
        badge_text="STAGE 2 OF 4 · INTEGRITY LEDGER",
    )
    explainer(
        "What this page does",
        "Keeps a permanent, verifiable receipt of actions (registrations, sign-ins, vault uploads, scans, "
        "detections, and simulated reports). Each entry's seal includes the previous entry's seal—so if "
        "anyone secretly edits an old row, the chain breaks at that exact record.",
        next_page="pages/3_Scan.py",
        next_label="Next step: 3 · Scan →",
    )

    records = list_records()
    step_card(
        "A",
        f"Live Ledger ({len(records)} chained {'entry' if len(records) == 1 else 'entries'})",
        "Record #1 (GENESIS) starts with 64 zeros as its previous hash. Every row after it links directly "
        "to the row above it and logs only IDs, counts, and hashes—never image bytes or filenames.",
        badge_html=status_badge("Privacy-Safe IDs Only", "ok"),
    )

    st.dataframe(
        records,
        width="stretch",
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("Row #", help="Sequential ledger record ID starting at 1 (GENESIS)."),
            "ts_utc": st.column_config.TextColumn("UTC Time", help="Exact UTC timestamp included inside this row's cryptographic seal."),
            "user": st.column_config.TextColumn("Actor"),
            "event": st.column_config.TextColumn("Action", help="Security lifecycle event (register, login, upload, scan_start, detect, report, etc.)."),
            "details_json": st.column_config.TextColumn("Sanitized Details", help="JSON metadata with filenames and raw image bytes stripped out."),
            "prev_hash": st.column_config.TextColumn("Previous Seal (prev_hash)", help="SHA-256 seal of the immediately preceding row ('0'*64 for GENESIS)."),
            "curr_hash": st.column_config.TextColumn("This Row's Seal (curr_hash)", help="SHA-256 computed over (id, ts_utc, user, event, details_json, prev_hash)."),
        },
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        step_card(
            "B",
            "Verify Real Audit Chain",
            "Recomputes every SHA-256 seal from record #1 forward to confirm nothing in the database was altered.",
            badge_html=status_badge("Read-Only Check", "ok"),
        )
        if st.button(
            "Verify chain",
            type="primary",
            help="Walks every record from GENESIS to the end and checks both prev_hash links and curr_hash digests.",
        ):
            _show_result(verify_chain(), "Real log")

    with col2:
        step_card(
            "C",
            "Safe Tamper Demo (In-Memory Copy)",
            "Clones the log in RAM, sneaks a fake edit into one row, and shows how verification pinpoints the exact broken link—leaving the real database untouched.",
            badge_html=status_badge("Real DB Untouched", "warning"),
        )
        if len(records) < 2:
            st.info("Add at least one more action (e.g., sign in or upload a photo) to run the tamper demo.")
            return
        ids = [r["id"] for r in records]
        target_id = st.selectbox(
            "Choose a record ID to tamper with (in a temporary RAM copy)",
            ids,
            index=len(ids) // 2,
            help="Only a temporary Python copy in memory is modified; your real SQLite audit_log table is never changed.",
        )
        if st.button("Tamper demo"):
            tampered = copy.deepcopy(records)
            idx = ids.index(target_id)
            victim = tampered[idx]
            details = json.loads(victim["details_json"])
            details["tampered"] = True
            original_details = victim["details_json"]
            victim["details_json"] = json.dumps(details, sort_keys=True, separators=(",", ":"))

            st.write(f"Edited `details_json` of record **#{target_id}** in the temporary RAM copy:")
            st.code(f"before: {original_details}\nafter:  {victim['details_json']}", language="text")
            recomputed = compute_record_hash(
                victim["id"],
                victim["ts_utc"],
                victim["user"],
                victim["event"],
                victim["details_json"],
                victim["prev_hash"],
            )
            lines = [
                f"record #{target_id} stored seal     = {victim['curr_hash']}",
                f"record #{target_id} recomputed seal = {recomputed}",
            ]
            if idx + 1 < len(tampered):
                nxt = tampered[idx + 1]
                lines.append(
                    f"record #{nxt['id']} prev_hash still points to {nxt['prev_hash'][:24]}... "
                    f"(mismatch!)"
                )
            st.code("\n".join(lines), language="text")
            _show_result(verify_records(tampered), "Tampered copy")
            _show_result(verify_chain(), "Real log (untouched)")


if __name__ == "__main__":
    main()
