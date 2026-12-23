"""Page 2: Tamper-evident hash-chained audit log (decluttered)."""

from __future__ import annotations

import copy
import json

import streamlit as st

from deepguard.audit import compute_record_hash, list_records, verify_chain, verify_records
from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.theme import explainer, hero, inject_theme

st.set_page_config(page_title="DeepGuard — Audit", page_icon="🧾", layout="wide")


def _show_result(res: dict, label: str) -> None:
    if res["ok"]:
        st.success(f"{label}: chain OK ({res['checked']} records verified).")
    else:
        st.error(f"{label}: BROKEN at record #{res['broken_id']} — {res['reason']}.")
        st.code(f"expected: {res['expected']}\nfound:    {res['found']}", language="text")


def main() -> None:
    init_db()
    inject_theme("audit")

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "Audit Chain",
        "Verify the tamper-evident hash chain of security actions without exposing photos or filenames.",
    )

    records = list_records()
    st.dataframe(
        records,
        use_container_width=True,
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("ID", help="Sequential ledger ID starting at 1 (GENESIS)."),
            "ts_utc": st.column_config.TextColumn("UTC Timestamp"),
            "user": st.column_config.TextColumn("User"),
            "event": st.column_config.TextColumn("Event"),
            "details_json": st.column_config.TextColumn("Details", help="IDs and hashes only — filenames and raw images are forbidden."),
            "prev_hash": st.column_config.TextColumn("prev_hash", help="SHA-256 of the preceding row ('0'*64 for GENESIS)."),
            "curr_hash": st.column_config.TextColumn("curr_hash", help="SHA-256 over (id, ts_utc, user, event, details_json, prev_hash)."),
        },
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        with st.container(border=True):
            st.markdown("**Verify Real Chain**")
            if st.button(
                "Verify chain",
                type="primary",
                help="Recomputes every SHA-256 link from GENESIS to the latest entry.",
            ):
                _show_result(verify_chain(), "Real log")

    with col2:
        with st.container(border=True):
            st.markdown("**Tamper Demo (In-Memory Copy)**")
            if len(records) < 2:
                st.caption("Perform at least one more action to enable the tamper demo.")
            else:
                ids = [r["id"] for r in records]
                target_id = st.selectbox(
                    "Record to edit in RAM copy",
                    ids,
                    index=len(ids) // 2,
                    help="Edits a temporary copy in memory; the SQLite audit_log table stays untouched.",
                )
                if st.button("Tamper demo"):
                    tampered = copy.deepcopy(records)
                    idx = ids.index(target_id)
                    victim = tampered[idx]
                    details = json.loads(victim["details_json"])
                    details["tampered"] = True
                    before = victim["details_json"]
                    victim["details_json"] = json.dumps(details, sort_keys=True, separators=(",", ":"))

                    recomputed = compute_record_hash(
                        victim["id"],
                        victim["ts_utc"],
                        victim["user"],
                        victim["event"],
                        victim["details_json"],
                        victim["prev_hash"],
                    )
                    lines = [
                        f"before: {before}",
                        f"after:  {victim['details_json']}",
                        f"stored curr_hash:     {victim['curr_hash']}",
                        f"recomputed SHA-256:   {recomputed}",
                    ]
                    if idx + 1 < len(tampered):
                        nxt = tampered[idx + 1]
                        lines.append(f"record #{nxt['id']} prev_hash: {nxt['prev_hash']} (broken link)")
                    st.code("\n".join(lines), language="text")
                    _show_result(verify_records(tampered), "Tampered copy")
                    _show_result(verify_chain(), "Real log (untouched)")

    explainer(
        "Record #1 is a GENESIS anchor with `prev_hash = '0' * 64`. Every subsequent event (register, login, "
        "upload, delete, scan, detect, report) hashes its fields together with the previous row's `curr_hash`, "
        "making silent edits detectable at the exact modified row."
    )


if __name__ == "__main__":
    main()
