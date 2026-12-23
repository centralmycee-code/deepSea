"""Page 3: Decluttered Scan & Detect — compact settings card, live-only stepper, 4 result tabs."""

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

from cryptography.fernet import InvalidToken
import streamlit as st

from deepguard.audit import append_event
from deepguard.auth import render_auth_gate
from deepguard.corpora import CATEGORIES, CORPORA_DIR
from deepguard.db import init_db
from deepguard.vault import (
    MISSING_FERNET_KEY_MSG,
    VaultKeyMissingError,
    get_fernet,
    has_fernet_key,
)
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
)
from onion_lab.start_lab import (
    RUNTIME_STATE_FILE,
    TOR_FALLBACK_BANNER,
    TOR_SOURCE_LABEL,
    start_lab,
    stop_lab,
    stop_service,
)

st.set_page_config(page_title="DeepGuard — Scan", page_icon="🔎", layout="wide")
ROOT = Path(__file__).resolve().parent.parent
QUERY_OPTIONS = ("Seeded query A (SIMULATED)", "Seeded no-match query B (SIMULATED)", "Vault image")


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
    res["execution"] = f"MPI ({n} ranks)"
    return res


def get_query(user: dict) -> dict:
    from deepguard.search_mpi import fingerprint_bytes

    c_rad, c_prev = st.columns([3.4, 1.0], vertical_alignment="center")
    with c_rad:
        choice = st.radio(
            "Query photo",
            QUERY_OPTIONS,
            horizontal=True,
            help="Select a synthetic demo query or one of your encrypted Vault images.",
        )

    if choice == QUERY_OPTIONS[2]:
        from deepguard.vault import get_vault_image_bytes, list_vault_images

        items = list_vault_images(user["id"])
        if not items:
            st.warning("Vault is empty — upload on 1_Vault or select Seeded query A.")
            return {"fp": None, "label": "vault", "raw": None, "image_id": "none", "vault_image_id": None, "is_public_test_image": False}
        by_lbl = {
            f"{i['filename']} ({i['image_id'][:8]}) [{'public test' if i.get('is_public_test_image') else 'private'}]": i
            for i in items
        }
        chosen = by_lbl[st.selectbox("Vault photo", list(by_lbl))]
        image_id = chosen["image_id"]
        try:
            raw = get_vault_image_bytes(user["id"], image_id)
        except (VaultKeyMissingError, InvalidToken) as exc:
            st.error(f"Cannot decrypt Vault image: {exc}")
            return {"fp": None, "label": "vault", "raw": None, "image_id": image_id, "vault_image_id": image_id, "is_public_test_image": False}
        with c_prev:
            if raw:
                st.image(raw, width=78)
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
        st.warning("Click 'Seed demo data' below first.")
        return {"fp": None, "label": rel, "raw": None, "image_id": rel, "vault_image_id": None, "is_public_test_image": False}
    raw = path.read_bytes()
    with c_prev:
        st.image(raw, width=78)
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
        return {"running": False, "status": "inaccessible", "mode": "stopped", "banner": None}
    try:
        data = json.loads(RUNTIME_STATE_FILE.read_text(encoding="utf-8"))
        svcs = data.get("services") or {}
        any_up = any(not s.get("stopped_for_demo") for s in svcs.values())
        return {
            "running": True,
            "status": "ok" if any_up else "inaccessible",
            "mode": data.get("mode", "local_simulation"),
            "banner": data.get("banner"),
        }
    except Exception:
        return {"running": False, "status": "inaccessible", "mode": "error", "banner": None}


def run_detection_on_matches(user: dict, scan_id: str, res: dict, det_threshold: float) -> None:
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


def _render_reverse_controls(qinfo: dict, prefix: str) -> tuple[bool, bool, bool]:
    provider_name, api_key = resolve_reverse_image_provider()
    use_rev = st.checkbox(
        REVERSE_IMAGE_LABEL,
        value=False,
        key=f"{prefix}_rev",
        help=f"OFF by default. Provider: {provider_name if api_key else 'unconfigured (reports inaccessible)'}.",
    )
    if not use_rev:
        return False, False, False
    if qinfo["vault_image_id"] is not None and not qinfo["is_public_test_image"]:
        st.error("Vault image lacks 'test image, safe to share publicly' mark on 1_Vault.")
        return True, False, False
    m = st.checkbox("Mark: 'test image, safe to share publicly'", value=False, key=f"{prefix}_rev_m")
    c = st.checkbox("Consent to send test image to provider", value=False, key=f"{prefix}_rev_c")
    return True, m, c


def _render_sources_table(res: dict) -> None:
    rows_html = []
    for cat, stats in res["summary"]["by_category"].items():
        lbl_pill = source_label_badge(stats.get("source_label", "SIMULATED"))
        is_down = stats["inaccessible"] > 0 and stats["match"] == 0 and stats["no_match"] == 0
        st_pill = (
            status_badge("UNREACHABLE", "unreachable")
            if is_down
            else (status_badge("PARTIAL", "warning") if stats["inaccessible"] > 0 else status_badge("OK", "ok"))
        )
        rows_html.append(
            f"<tr><td><strong>{html.escape(cat)}</strong></td>"
            f"<td>{lbl_pill}</td>"
            f"<td>{st_pill}</td>"
            f"<td>{stats['selected']}</td>"
            f"<td><strong>{stats['match']}</strong></td>"
            f"<td>{stats['no_match']}</td>"
            f"<td>{stats['inaccessible']}</td></tr>"
        )
    st.markdown(
        '<table class="dg-table"><thead><tr>'
        "<th>Source</th><th>Type</th><th>Status</th><th>Checked</th><th>Matches</th><th>No Match</th><th>Unreachable</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table>",
        unsafe_allow_html=True,
    )


def render_result(res: dict) -> None:
    t = res["summary"]["total"]
    det = res.get("detection") or {}
    comp_badge = status_badge("GPU", "gpu") if det.get("is_cuda") else status_badge("CPU", "cpu")

    summary_line = (
        f"{t['match']} of {t['selected']} qualify; "
        f"{t['no_match']} no match; "
        f"{t['inaccessible']} unreachable"
    )
    st.markdown(
        f'<div class="dg-glass" style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:0.6rem;">'
        f"<div><strong style='font-size:1.15rem;color:#EEEAD7;'>{html.escape(summary_line)}</strong> "
        f"<span style='font-size:0.9rem;color:#EEEAD7;'>({res['execution']} · {res['wall_time_s']:.3f} s)</span></div>"
        f"<div>{comp_badge}</div></div>",
        unsafe_allow_html=True,
    )

    tab_matches, tab_all, tab_sources, tab_acc = st.tabs(
        ["Matches", "Candidates", "Sources", "Accuracy"]
    )

    with tab_matches:
        st.caption("60% threshold: Project rule, not an identity match · Deepfake score: Model output, not proof")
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
                "license": r.get("license", ""),
                "candidate_id": r["rel"],
            }
            for r in res["results"]
            if r.get("qualifies") and r.get("status") == "match"
        ]
        if qualifying_rows:
            st.dataframe(qualifying_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("0 qualifying matches in this run.")

    with tab_all:
        cols = [
            "status",
            "source_label",
            "similarity",
            "exact_sha256",
            "deepfake_likelihood_pct",
            "deepfake_label",
            "source_category",
            "source_ref",
            "license",
            "creator",
            "rel",
            "rank",
            "reason",
        ]
        st.dataframe([{k: r.get(k) for k in cols} for r in res["results"]], use_container_width=True, hide_index=True)

    with tab_sources:
        if res.get("onion_banner"):
            st.caption(f"Note: {res['onion_banner']}")
        _render_sources_table(res)
        if res.get("source_status_rows"):
            st.dataframe(res["source_status_rows"], use_container_width=True, hide_index=True)
        tm = res.get("timing")
        if tm:
            st.caption(
                f"Local compute (max rank): `{tm['max_local_compute_s']:.4f} s` · "
                f"Remote URL I/O (max rank): `{tm['max_remote_io_s']:.4f} s`"
            )
        st.dataframe(res["per_rank"], use_container_width=True, hide_index=True)

    with tab_acc:
        ev = res.get("evaluation")
        if ev is None:
            st.caption("Ground-truth evaluation applies only to the seeded synthetic queries.")
        else:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("TP", ev["tp"])
            e2.metric("FP", ev["fp"])
            e3.metric("FN", ev["fn"])
            e4.metric("TN", ev["tn"])
            if ev["false_positives"]:
                st.caption(f"False positives: `{', '.join(ev['false_positives'])}`")
            if ev["false_negatives"]:
                st.caption(f"False negatives: `{', '.join(ev['false_negatives'])}`")
            if ev["true_matches_in_inaccessible_sources"]:
                st.caption(f"Matches in unreachable sources: `{', '.join(ev['true_matches_in_inaccessible_sources'])}`")


def main() -> None:
    from deepguard.search_mpi import ScanSelectionError, evaluate, load_sources, run_search, select_candidates

    init_db()
    inject_theme("scan")

    user = render_auth_gate()
    if user is None:
        return

    hero(
        "Scan",
        "Search sources in parallel and score visual matches.",
        badge_html=status_badge("SIMULATED", "simulated"),
        icon_name="search",
    )

    if not has_fernet_key():
        st.error(MISSING_FERNET_KEY_MSG)

    sources = load_sources()
    cats: list[str] = []
    files: list[str] = []
    use_openverse = use_wikimedia = use_reverse = use_auth_url = use_onion_lab = False
    openverse_kw = wikimedia_kw = "abstract geometric pattern"
    openverse_limit = wikimedia_limit = 10
    rev_marked_public = rev_consent = auth_confirmed = False
    auth_urls_text = ""
    onion_snap = _onion_runtime_snapshot()

    with st.container(border=True):
        qinfo = get_query(user) if sources else {"fp": None, "raw": None, "image_id": "none", "vault_image_id": None, "is_public_test_image": False}
        mode = st.radio("Mode", ("General Scan (4 SIMULATED categories)", "Custom Scan"), horizontal=True)

        if mode.startswith("General"):
            with st.expander("Optional live sources (default OFF)", expanded=False):
                g1, g2, g3 = st.columns(3)
                with g1:
                    use_openverse = st.checkbox(OPENVERSE_LABEL, value=False, key="gen_ov")
                    if use_openverse:
                        openverse_kw = st.text_input("Keywords", value=openverse_kw, key="gen_ov_kw")
                        openverse_limit = int(st.number_input("Limit (<=30)", 1, 30, 10, key="gen_ov_lim"))
                with g2:
                    use_wikimedia = st.checkbox(WIKIMEDIA_LABEL, value=False, key="gen_wm")
                    if use_wikimedia:
                        wikimedia_kw = st.text_input("Keywords", value=wikimedia_kw, key="gen_wm_kw")
                        wikimedia_limit = int(st.number_input("Limit (<=30)", 1, 30, 10, key="gen_wm_lim"))
                with g3:
                    use_reverse, rev_marked_public, rev_consent = _render_reverse_controls(qinfo, "gen")
        else:
            sc1, sc2 = st.columns(2)
            with sc1:
                cats = st.multiselect("SIMULATED categories", CATEGORIES)
                by_rel = {f"{s['rel']}": s["rel"] for s in sources}
                files = [by_rel[x] for x in st.multiselect("Individual SIMULATED files", list(by_rel))]
            with sc2:
                use_openverse = st.checkbox(OPENVERSE_LABEL, value=False, key="cust_ov")
                if use_openverse:
                    openverse_kw = st.text_input("Openverse keywords", value=openverse_kw, key="cust_ov_kw")
                use_wikimedia = st.checkbox(WIKIMEDIA_LABEL, value=False, key="cust_wm")
                if use_wikimedia:
                    wikimedia_kw = st.text_input("Wikimedia keywords", value=wikimedia_kw, key="cust_wm_kw")
                use_reverse, rev_marked_public, rev_consent = _render_reverse_controls(qinfo, "cust")
                use_auth_url = st.checkbox(AUTHORIZED_URL_LABEL, value=False, key="cust_au")
                if use_auth_url:
                    auth_urls_text = st.text_area("Authorized URLs", placeholder="https://example.com", height=68)
                    auth_confirmed = st.checkbox("I own or am authorized to scan this site", value=False)
                use_onion_lab = st.checkbox(
                    f"{TOR_SOURCE_LABEL} [{onion_snap['status']}]",
                    value=False,
                    key="cust_tor",
                    help="Self-hosted 127.0.0.1 synthetic Onion Lab (never crawls third-party onion sites).",
                )
                if use_onion_lab:
                    if onion_snap.get("banner"):
                        st.caption(onion_snap["banner"])
                    lb1, lb2, lb3 = st.columns(3)
                    if lb1.button("Start lab", key="btn_start_onion"):
                        start_lab(no_tor=True if os.name == "nt" else None, publish_timeout_s=30.0)
                        st.rerun()
                    if lb2.button("Stop svc 2", key="btn_stop_svc2", disabled=not onion_snap["running"]):
                        stop_service(2)
                        st.rerun()
                    if lb3.button("Stop lab", key="btn_stop_onion", disabled=not onion_snap["running"]):
                        stop_lab()
                        st.rerun()

        o1, o2, o3 = st.columns([1.2, 1.2, 0.8])
        with o1:
            inacc = st.selectbox(
                "Demo unreachable source",
                ["(none)", *CATEGORIES, *[s["rel"] for s in sources]],
                help="Simulates an offline source to separate 'unreachable' from 'no match'.",
            )
            inaccessible = [] if inacc == "(none)" else [inacc]
        with o2:
            det_threshold = float(
                st.slider(
                    "Deepfake cutoff (%)",
                    10,
                    90,
                    50,
                    5,
                    help="Model probability cutoff (default 50%, ±10% uncertain band).",
                )
            )
        with o3:
            launcher = mpi_launcher()
            n_ranks = int(st.number_input("MPI ranks", 1, 8, 2)) if launcher else 1
            if not launcher:
                st.text_input("MPI ranks", value="1 (in-process)", disabled=True, help="Single-process fallback on laptop.")

        btn_run_col, btn_seed_col, _ = st.columns([1.1, 1.1, 2.2])
        with btn_run_col:
            run_clicked = st.button("Run scan", type="primary", disabled=(qinfo["fp"] is None))
        with btn_seed_col:
            seed_clicked = st.button("Seed demo data", help="Deterministically (re)build the 45 SIMULATED test files.")

    if seed_clicked:
        from deepguard.seeder import seed_demo

        rows = seed_demo()
        st.success(f"Seeded {len(rows)} deterministic SIMULATED files.")
        st.rerun()

    stepper_placeholder = st.empty()

    if run_clicked and qinfo["fp"] is not None:
        try:
            get_fernet()
        except VaultKeyMissingError as exc:
            st.error(str(exc))
            return
        query_fp = qinfo["fp"]
        has_ext = use_openverse or use_wikimedia or use_reverse or use_auth_url or use_onion_lab
        if mode.startswith("Custom") and not cats and not files and not has_ext:
            st.error("Custom scan: select at least one source.")
            return

        stepper_placeholder.markdown(render_scan_stepper_html(1), unsafe_allow_html=True)
        extra_candidates: list[dict] = []
        source_status_rows: list[dict] = []
        onion_banner: str | None = None

        if use_openverse:
            disc = discover_openverse_candidates(openverse_kw, page_size=openverse_limit)
            source_status_rows.append({"source": "openverse", "label": OPENVERSE_LABEL, "status": "ok" if disc["status"] == "ok" else "inaccessible", "urls": len(disc.get("candidates", [])), "detail": disc.get("reason", "")})
            if disc["status"] == "ok":
                extra_candidates.extend(disc["candidates"])
            else:
                extra_candidates.append({"rel": "live_openverse/inaccessible", "source_category": "live_openverse", "source_label": OPENVERSE_LABEL, "simulated": False, "is_remote": True, "fetch_kind": "inaccessible_precheck", "ref_type": "url", "source_ref": "https://api.openverse.org/v1/images/", "precheck_reason": disc["reason"]})

        if use_wikimedia:
            disc_wm = discover_wikimedia_candidates(wikimedia_kw, limit=wikimedia_limit)
            source_status_rows.append({"source": "wikimedia", "label": WIKIMEDIA_LABEL, "status": "ok" if disc_wm["status"] == "ok" else "inaccessible", "urls": len(disc_wm.get("candidates", [])), "detail": disc_wm.get("reason", "")})
            if disc_wm["status"] == "ok":
                extra_candidates.extend(disc_wm["candidates"])
            else:
                extra_candidates.append({"rel": "live_wikimedia/inaccessible", "source_category": "live_wikimedia", "source_label": WIKIMEDIA_LABEL, "simulated": False, "is_remote": True, "fetch_kind": "inaccessible_precheck", "ref_type": "url", "source_ref": "https://commons.wikimedia.org/w/api.php", "precheck_reason": disc_wm["reason"]})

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
            source_status_rows.append({"source": f"reverse ({disc_rev.get('provider')})", "label": REVERSE_IMAGE_LABEL, "status": "ok" if disc_rev["status"] == "ok" else "inaccessible", "urls": len(disc_rev.get("candidates", [])), "detail": disc_rev.get("reason", "")})
            if disc_rev["status"] == "ok":
                extra_candidates.extend(disc_rev["candidates"])
            else:
                extra_candidates.append({"rel": "reverse_image/inaccessible", "source_category": "reverse_image", "source_label": REVERSE_IMAGE_LABEL, "simulated": False, "is_remote": True, "fetch_kind": "inaccessible_precheck", "ref_type": "url", "source_ref": "reverse_image://provider", "precheck_reason": disc_rev["reason"]})

        if use_auth_url:
            raw_urls = [u.strip() for line in auth_urls_text.splitlines() for u in line.split(",") if u.strip()]
            if not raw_urls:
                stepper_placeholder.empty()
                st.error("Enter at least one http/https URL.")
                return
            try:
                disc_au = discover_authorized_url_candidates(raw_urls, authorized_confirmed=auth_confirmed, user=user["username"])
            except AuthorizationRequiredError as exc:
                stepper_placeholder.empty()
                st.error(str(exc))
                return
            for p in disc_au["pages"]:
                source_status_rows.append({"source": p["url"], "label": AUTHORIZED_URL_LABEL, "status": p["status"], "urls": p.get("images_discovered", 0), "detail": p.get("reason", "")})
            extra_candidates.extend(disc_au["candidates"])

        if use_onion_lab:
            from crawler.tor_source import discover_onion_lab_candidates

            disc_tor = discover_onion_lab_candidates()
            onion_banner = disc_tor.get("banner")
            if disc_tor["services"]:
                for svc in disc_tor["services"]:
                    source_status_rows.append({"source": svc["service"], "label": TOR_SOURCE_LABEL, "status": svc["status"], "urls": svc.get("images", 0), "detail": svc.get("reason") or (TOR_FALLBACK_BANNER if svc.get("local_fallback") else "Tor")})
            else:
                source_status_rows.append({"source": "onion_lab", "label": TOR_SOURCE_LABEL, "status": "inaccessible", "urls": 0, "detail": disc_tor.get("reason", "")})
                extra_candidates.append({"rel": "onion_lab/not_started", "source_category": "onion_lab", "source_label": TOR_SOURCE_LABEL, "simulated": True, "is_remote": True, "fetch_kind": "inaccessible_precheck", "ref_type": "url", "source_ref": "onion_lab://stopped", "precheck_reason": disc_tor.get("reason", "not started")})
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

        stepper_placeholder.markdown(render_scan_stepper_html(2), unsafe_allow_html=True)
        scan_id = str(uuid.uuid4())
        append_event(
            user["username"],
            "scan_start",
            {
                "scan_id": scan_id,
                "mode": "general" if mode.startswith("General") else "custom",
                "query_sha256": query_fp["sha256"],
                "categories": sorted({s["source_category"] for s in scan_selected}),
                "n_sources": len(scan_selected),
                "inaccessible": inaccessible,
                "ranks": int(n_ranks),
            },
        )

        extra_json_path: Path | None = None
        try:
            stepper_placeholder.markdown(render_scan_stepper_html(3), unsafe_allow_html=True)
            if launcher:
                args = ["--query-sha", query_fp["sha256"], "--query-phash", query_fp["phash64"], "--inaccessible", ",".join(inaccessible)]
                if extra_candidates:
                    extra_json_path = Path(tempfile.mkdtemp()) / "extra_candidates.json"
                    extra_json_path.write_text(json.dumps(extra_candidates), encoding="utf-8")
                    args += ["--extra-candidates-json", str(extra_json_path)]
                if mode.startswith("Custom"):
                    args += ["--mode", "custom", "--categories", ",".join(cats), "--files", ",".join(files)]
                res = run_via_subprocess(launcher, int(n_ranks), args)
                stepper_placeholder.markdown(render_scan_stepper_html(4), unsafe_allow_html=True)
            else:
                def _on_prog(i: int, total_n: int) -> None:
                    if i == total_n:
                        stepper_placeholder.markdown(render_scan_stepper_html(4), unsafe_allow_html=True)

                res = run_search(query_fp, scan_selected, CORPORA_DIR, inaccessible, progress=_on_prog)
                res["evaluation"] = evaluate(res)
                res["execution"] = "1 rank (in-process)"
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

        stepper_placeholder.markdown(render_scan_stepper_html(5), unsafe_allow_html=True)
        run_detection_on_matches(user, scan_id, res, det_threshold)
        stepper_placeholder.empty()  # Show live stepper ONLY while running
        st.session_state["last_scan"] = res

    if "last_scan" in st.session_state:
        render_result(st.session_state["last_scan"])

    explainer(
        "Rank 0 broadcasts the fingerprint, `Scatterv` splits candidates across MPI ranks, workers compute "
        "Hamming similarity in RAM, and `Gatherv` deduplicates results. Qualifying matches go to the ViT classifier.",
        title="Details",
    )
    explainer(
        "60% similarity is a project rule, not an identity match. Deepfake scores (0–100%) are model outputs, "
        "not proof or manipulated-pixel percentages. Live search covers only configured public APIs and "
        "authorized pages; the Tor lab is self-hosted and simulated."
        + (f"\n\nActive detector note: {st.session_state['last_scan']['detection']['banner']}"
           if st.session_state.get("last_scan", {}).get("detection", {}).get("banner") else ""),
        title="Limitations",
    )


if __name__ == "__main__":
    main()
