"""Page 2: Tamper-evident hash-chained audit log."""

from __future__ import annotations

import copy
import json

import streamlit as st

from deepguard.audit import compute_record_hash, list_records, verify_chain, verify_records
from deepguard.auth import render_auth_gate
from deepguard.db import init_db
from deepguard.ui import render_environment_banners

st.set_page_config(page_title="DeepGuard — Audit Chain", page_icon="🧾", layout="wide")


def _show_result(res: dict, label: str) -> None:
    if res["ok"]:
        st.success(f"{label}: chain OK — {res['checked']} records verified.")
    else:
        st.error(f"{label}: chain BROKEN at record id **{res['broken_id']}** — {res['reason']}.")
        st.code(f"expected: {res['expected']}\nfound:    {res['found']}", language="text")


def main() -> None:
    init_db()
    render_environment_banners()
    st.header("Audit Chain (SHA-256 hash-linked)")

    user = render_auth_gate()
    if user is None:
        st.info("Please sign in above to view the audit log.")
        return

    st.caption(
        "curr_hash = SHA-256(id, ts_utc, user, event, details_json, prev_hash). "
        "Records store only IDs and hashes — never images or filenames."
    )

    records = list_records()
    st.write(f"**{len(records)} records** in the real audit log.")
    st.dataframe(records, width="stretch", hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Verify chain")
        if st.button("Verify chain", type="primary"):
            _show_result(verify_chain(), "Real log")

    with col2:
        st.subheader("Tamper demo (in-memory copy)")
        if len(records) < 2:
            st.info("Need at least 2 records. Upload/delete an image or log in again first.")
            return
        ids = [r["id"] for r in records]
        target_id = st.selectbox("Record to tamper with", ids, index=len(ids) // 2)
        if st.button("Tamper demo"):
            tampered = copy.deepcopy(records)
            idx = ids.index(target_id)
            victim = tampered[idx]
            details = json.loads(victim["details_json"])
            details["tampered"] = True
            original_details = victim["details_json"]
            victim["details_json"] = json.dumps(details, sort_keys=True, separators=(",", ":"))

            st.write(f"Edited `details_json` of record **{target_id}** in a copy:")
            st.code(f"before: {original_details}\nafter:  {victim['details_json']}", language="text")
            recomputed = compute_record_hash(
                victim["id"], victim["ts_utc"], victim["user"], victim["event"],
                victim["details_json"], victim["prev_hash"],
            )
            st.write("Broken link:")
            lines = [
                f"record {target_id}.curr_hash (stored)     = {victim['curr_hash']}",
                f"record {target_id} recomputed SHA-256     = {recomputed}",
            ]
            if idx + 1 < len(tampered):
                nxt = tampered[idx + 1]
                lines.append(
                    f"record {nxt['id']}.prev_hash points to     = {nxt['prev_hash']} "
                    f"(no longer matches recomputed hash of {target_id})"
                )
            st.code("\n".join(lines), language="text")
            _show_result(verify_records(tampered), "Tampered copy")
            _show_result(verify_chain(), "Real log (untouched)")


if __name__ == "__main__":
    main()
