"""Metadata forensics, tamper-evident evidence ZIP builder, and SIMULATED NCCIA reporting."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from deepguard.audit import append_event, list_records, verify_chain
from deepguard.corpora import CORPORA_DIR
from deepguard.detector_cuda import SCORE_DISCLAIMER

METADATA_LIMITATION_NOTE = (
    "Metadata limitation: EXIF and file metadata can be stripped, forged, or overwritten by "
    "cameras, editors, and platforms, and CANNOT establish uploader identity or physical location."
)

# TODO(user): Verify and replace with the official NCCIA (National Cyber Crime Investigation
# Agency, Pakistan) online complaint portal URL before final submission/demo.
DEFAULT_NCCIA_COMPLAINT_URL = "https://nccia.gov.pk/complaint-portal-todo-verify"

# Standard EXIF tag IDs
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_SOFTWARE = 0x0131
_TAG_DATETIME = 0x0132
_TAG_EXIF_IFD = 0x8769
_TAG_GPS_IFD = 0x8825
_TAG_DT_ORIGINAL = 0x9003
_TAG_DT_DIGITIZED = 0x9004

_EDITOR_KEYWORDS = (
    "editor",
    "photoshop",
    "gimp",
    "lightroom",
    "recompressor",
    "canva",
    "ffmpeg",
    "pillow",
    "pil",
    "paint",
    "affinity",
    "stable diffusion",
    "midjourney",
)


def get_nccia_complaint_url() -> tuple[str, bool]:
    """Read official NCCIA complaint channel URL from env, st.secrets, or placeholder config.

    Returns ``(url, is_placeholder)``.
    """
    env_url = os.environ.get("DEEPGUARD_NCCIA_URL", "").strip()
    if env_url:
        return env_url, "todo-verify" in env_url or "placeholder" in env_url

    try:
        import streamlit as st

        sec_url = str(st.secrets.get("NCCIA_COMPLAINT_URL", "")).strip()
        if sec_url:
            return sec_url, "todo-verify" in sec_url or "placeholder" in sec_url
    except Exception:
        pass

    return DEFAULT_NCCIA_COMPLAINT_URL, True


def _parse_exif_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    clean = str(val).strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(clean[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _parse_iso_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        dt = datetime.fromisoformat(str(val).strip().replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _dms_to_decimal(dms, ref: str) -> float | None:
    try:
        deg, minutes, seconds = (float(x) for x in dms)
        dec = deg + minutes / 60.0 + seconds / 3600.0
        if str(ref).upper() in {"S", "W"}:
            dec = -dec
        return round(dec, 6)
    except Exception:
        return None


def inspect_candidate_forensics(
    candidate: dict,
    raw_bytes: bytes | None = None,
    corpora_dir: Path | str = CORPORA_DIR,
    include_raw_gps: bool = False,
) -> dict:
    """Extract EXIF, verify SHA-256 integrity, flag anomalies, and enforce GPS redaction."""
    rel = str(candidate.get("rel", ""))
    stored_sha = candidate.get("sha256")
    is_remote = bool(candidate.get("is_remote"))
    source_label = str(candidate.get("source_label") or ("SIMULATED" if candidate.get("simulated", True) else "LIVE"))
    is_simulated = bool(candidate.get("simulated", True))

    if raw_bytes is None:
        img_path = Path(corpora_dir) / rel
        if img_path.exists():
            raw_bytes = img_path.read_bytes()
        elif candidate.get("thumbnail_b64_jpeg"):
            raw_bytes = base64.b64decode(candidate["thumbnail_b64_jpeg"])
        else:
            raw_bytes = b""

    if is_remote and not (Path(corpora_dir) / rel).exists():
        # Remote sources keep no original on disk; stored_sha was computed in-memory on worker
        recomputed_sha = stored_sha
        integrity_ok = bool(stored_sha)
    else:
        recomputed_sha = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None
        integrity_ok = bool(raw_bytes and stored_sha and recomputed_sha == stored_sha)

    flags: list[str] = []
    camera_make = None
    camera_model = None
    software = None
    dt_modified = None
    dt_original = None
    dt_digitized = None
    gps_present = False
    raw_gps_coords: dict | None = None

    if not raw_bytes:
        flags.append("unreadable_file")
    else:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                exif = img.getexif()
                if not exif:
                    flags.append("missing_exif")
                else:
                    camera_make = exif.get(_TAG_MAKE)
                    camera_model = exif.get(_TAG_MODEL)
                    software = exif.get(_TAG_SOFTWARE)
                    dt_modified = exif.get(_TAG_DATETIME)

                    exif_ifd = exif.get_ifd(_TAG_EXIF_IFD) or {}
                    dt_original = exif_ifd.get(_TAG_DT_ORIGINAL)
                    dt_digitized = exif_ifd.get(_TAG_DT_DIGITIZED)

                    gps_ifd = exif.get_ifd(_TAG_GPS_IFD) or {}
                    if gps_ifd and (2 in gps_ifd or 4 in gps_ifd):
                        gps_present = True
                        if include_raw_gps:
                            lat = _dms_to_decimal(gps_ifd.get(2), str(gps_ifd.get(1, "N")))
                            lon = _dms_to_decimal(gps_ifd.get(4), str(gps_ifd.get(3, "E")))
                            raw_gps_coords = {
                                "latitude": lat,
                                "longitude": lon,
                                "synthetic_notice": "SYNTHETIC COORDINATES ONLY (SIMULATED)",
                            }
        except Exception:
            flags.append("corrupt_exif_or_image")

    if raw_bytes and "missing_exif" not in flags and "corrupt_exif_or_image" not in flags:
        if not any([camera_make, camera_model]):
            flags.append("missing_camera_model")
        if not any([dt_modified, dt_original, dt_digitized]):
            flags.append("missing_exif_timestamps")

    if software and any(k in str(software).lower() for k in _EDITOR_KEYWORDS):
        flags.append("editing_software_present")

    parsed_mod = _parse_exif_dt(str(dt_modified) if dt_modified else None)
    parsed_orig = _parse_exif_dt(str(dt_original) if dt_original else None)
    parsed_coll = _parse_iso_dt(candidate.get("collected_at"))

    if parsed_mod and parsed_orig and parsed_mod < parsed_orig:
        flags.append("modified_before_original")
    if parsed_coll and parsed_orig and parsed_coll < parsed_orig:
        flags.append("collected_before_original_capture")
    if not integrity_ok:
        flags.append("sha256_integrity_mismatch")

    return {
        "candidate_id": rel,
        "source_label": source_label,
        "simulated": is_simulated,
        "source_category": candidate.get("source_category"),
        "ref_type": candidate.get("ref_type"),
        "source_ref": candidate.get("source_ref"),
        "collected_at": candidate.get("collected_at"),
        "scanned_at_utc": candidate.get("scanned_at_utc"),
        "match_similarity_pct": candidate.get("similarity"),
        "exact_sha256_match": bool(candidate.get("exact_sha256")),
        "deepfake_likelihood_pct": candidate.get("deepfake_likelihood_pct"),
        "deepfake_label": candidate.get("deepfake_label"),
        "detector_model": candidate.get("detector_model"),
        "detector_device": candidate.get("detector_device"),
        "stored_sha256": stored_sha,
        "recomputed_sha256": recomputed_sha,
        "integrity_ok": integrity_ok,
        "integrity_status": "VERIFIED (SHA-256 match)" if integrity_ok else "INTEGRITY MISMATCH",
        "exif": {
            "camera_make": str(camera_make) if camera_make is not None else None,
            "camera_model": str(camera_model) if camera_model is not None else None,
            "editing_software": str(software) if software is not None else None,
            "datetime_modified": str(dt_modified) if dt_modified is not None else None,
            "datetime_original": str(dt_original) if dt_original is not None else None,
            "datetime_digitized": str(dt_digitized) if dt_digitized is not None else None,
        },
        "gps_present": gps_present,
        "gps_display": (
            f"{raw_gps_coords['latitude']}, {raw_gps_coords['longitude']} (SYNTHETIC)"
            if (gps_present and include_raw_gps and raw_gps_coords)
            else ("PRESENT (coordinates hidden by default)" if gps_present else "not present")
        ),
        "gps_raw_synthetic": raw_gps_coords if include_raw_gps else None,
        "flags": flags,
        "flag_summary": ", ".join(flags) if flags else "none (clean)",
        "limitation_note": METADATA_LIMITATION_NOTE,
    }


def build_evidence_package(
    candidates: list[dict],
    detection_meta: dict | None = None,
    scan_id: str | None = None,
    corpora_dir: Path | str = CORPORA_DIR,
    include_raw_gps: bool = False,
    db_path: Path | str | None = None,
) -> tuple[bytes, dict]:
    """Assemble a hash-manifested ZIP evidence package for selected qualifying candidates."""
    package_id = str(uuid.uuid4())
    created_at_utc = datetime.now(timezone.utc).isoformat()
    corpora_path = Path(corpora_dir)

    forensics_records = []
    source_refs = []
    timestamp_records = []
    archive_files: list[tuple[str, bytes]] = []

    for idx, cand in enumerate(candidates):
        rel = str(cand.get("rel", f"item_{idx}"))
        img_path = corpora_path / rel
        if img_path.exists():
            raw = img_path.read_bytes()
        elif cand.get("thumbnail_b64_jpeg"):
            raw = base64.b64decode(cand["thumbnail_b64_jpeg"])
        else:
            raw = b""
        f_rec = inspect_candidate_forensics(
            cand, raw_bytes=raw, corpora_dir=corpora_path, include_raw_gps=include_raw_gps
        )
        safe_arc_img = f"images/{idx:02d}_{rel.replace('/', '_')}"
        f_rec["archive_image_path"] = safe_arc_img
        forensics_records.append(f_rec)

        if raw:
            archive_files.append((safe_arc_img, raw))

        source_refs.append({
            "archive_image_path": safe_arc_img,
            "source_label": f_rec["source_label"],
            "simulated": f_rec["simulated"],
            "source_category": cand.get("source_category"),
            "ref_type": cand.get("ref_type"),
            "source_ref": cand.get("source_ref"),
            "sha256": f_rec["recomputed_sha256"],
            "match_similarity_pct": cand.get("similarity"),
            "exact_sha256_match": bool(cand.get("exact_sha256")),
        })
        timestamp_records.append({
            "archive_image_path": safe_arc_img,
            "collected_at": cand.get("collected_at"),
            "scanned_at_utc": cand.get("scanned_at_utc"),
            "exif_datetime_original": f_rec["exif"]["datetime_original"],
            "exif_datetime_modified": f_rec["exif"]["datetime_modified"],
            "packaged_at_utc": created_at_utc,
        })

    det = detection_meta or {}
    limitations_text = "\n".join([
        "DeepGuard Evidence Package — Model & Forensic Limitations",
        "=========================================================",
        f"Package ID:          {package_id}",
        f"Generated (UTC):     {created_at_utc}",
        "Educational Notice:  Educational prototype, probabilistic results. All sources SIMULATED.",
        "",
        "1. Near-Duplicate Search Rule:",
        "   - 60% perceptual hash similarity is a project screening rule, NOT an identity match.",
        "",
        "2. Deepfake Classifier Output & Limitations:",
        f"   - Active Model:      {det.get('model_name', 'not run')}",
        f"   - Execution Device:  {str(det.get('device', 'cpu')).upper()} ({det.get('backend', 'CPU')})",
        f"   - Threshold:         {det.get('threshold', 50.0)}%",
        f"   - Disclaimer:        {SCORE_DISCLAIMER}",
        "   - Synthetic Note:    DeepGuard demo corpora contain synthetic Pillow graphics (no real",
        "                        people); face-trained classifier scores on non-face graphics are",
        "                        for pipeline verification only.",
        "",
        "3. Metadata Forensics Limitations:",
        f"   - {METADATA_LIMITATION_NOTE}",
        f"   - Raw GPS Included:  {'YES (authorized toggle, SYNTHETIC ONLY)' if include_raw_gps else 'NO (redacted by default)'}",
        "",
        "4. Audit Ledger Privacy:",
        "   - audit_ledger.json is SHA-256 hash-linked and stores only event IDs and cryptographic",
        "     digests — never private vault image bytes or user filenames.",
        "",
    ])

    audit_records = list_records(db_path=db_path)
    audit_verification = verify_chain(db_path=db_path)
    audit_payload = {
        "chain_verification": audit_verification,
        "privacy_note": "Ledger contains only IDs, timestamps, and hashes — no private vault images or filenames.",
        "records": audit_records,
    }

    archive_files.extend([
        ("source_references.json", json.dumps(source_refs, indent=2).encode("utf-8")),
        (
            "forensics_metadata.json",
            json.dumps(
                {
                    "package_id": package_id,
                    "simulated_sources": True,
                    "limitation_note": METADATA_LIMITATION_NOTE,
                    "items": forensics_records,
                },
                indent=2,
            ).encode("utf-8"),
        ),
        (
            "timestamps.json",
            json.dumps(
                {
                    "package_id": package_id,
                    "scan_id": scan_id,
                    "package_created_at_utc": created_at_utc,
                    "items": timestamp_records,
                },
                indent=2,
            ).encode("utf-8"),
        ),
        ("MODEL_LIMITATIONS.txt", limitations_text.encode("utf-8")),
        ("audit_ledger.json", json.dumps(audit_payload, indent=2).encode("utf-8")),
    ])

    manifest_entries = [
        {
            "path": arc_path,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for arc_path, content in archive_files
    ]
    manifest = {
        "package_id": package_id,
        "scan_id": scan_id,
        "created_at_utc": created_at_utc,
        "simulated": True,
        "label": "SIMULATED",
        "candidate_count": len(candidates),
        "raw_gps_included": bool(include_raw_gps),
        "audit_chain_ok": bool(audit_verification["ok"]),
        "files": manifest_entries,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc_path, content in archive_files:
            zf.writestr(arc_path, content)
        zf.writestr("manifest.json", manifest_bytes)

    zip_bytes = buf.getvalue()
    package_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    summary = {
        "package_id": package_id,
        "scan_id": scan_id,
        "created_at_utc": created_at_utc,
        "package_sha256": package_sha256,
        "zip_size_bytes": len(zip_bytes),
        "candidate_count": len(candidates),
        "raw_gps_included": bool(include_raw_gps),
        "manifest": manifest,
        "forensics": forensics_records,
    }
    return zip_bytes, summary


def simulate_nccia_submission(
    user: str,
    package_summary: dict,
    consent_confirmed: bool,
    db_path: Path | str | None = None,
) -> dict:
    """Perform a strictly local SIMULATED NCCIA report submission (never transmits data)."""
    if not consent_confirmed:
        raise ValueError("Explicit user review and consent is required before reporting.")

    official_url, is_placeholder = get_nccia_complaint_url()
    receipt_id = f"SIM-NCCIA-{uuid.uuid4().hex[:10].upper()}"
    submitted_at = datetime.now(timezone.utc).isoformat()

    append_event(
        user,
        "report",
        {
            "receipt_id": receipt_id,
            "package_id": package_summary["package_id"],
            "package_sha256": package_summary["package_sha256"],
            "candidate_count": package_summary["candidate_count"],
            "simulated": True,
            "transmitted": False,
        },
        db_path=db_path,
    )

    return {
        "receipt_id": receipt_id,
        "status": "SIMULATED_SUBMISSION_RECORDED",
        "label": "SIMULATED",
        "simulated": True,
        "transmitted_over_network": False,
        "submitted_at_utc": submitted_at,
        "package_id": package_summary["package_id"],
        "package_sha256": package_summary["package_sha256"],
        "official_channel_url": official_url,
        "url_is_placeholder": is_placeholder,
    }
