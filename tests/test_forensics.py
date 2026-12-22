"""Fast tests for metadata forensics flags, GPS redaction, ZIP manifest hashes, and SIMULATED report."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

from deepguard.audit import list_records, verify_chain
from deepguard.forensics import (
    build_evidence_package,
    inspect_candidate_forensics,
    simulate_nccia_submission,
)
from deepguard.search_mpi import fingerprint_bytes, load_sources, run_search
from deepguard.seeder import seed_demo


def test_forensics_flags_and_gps_redaction(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    qfp = fingerprint_bytes((tmp_path / "query" / "query.png").read_bytes())
    scan = run_search(qfp, load_sources(tmp_path), tmp_path)
    by_rel = {r["rel"]: r for r in scan["results"]}

    # Case 7: stripped EXIF
    f_stripped = inspect_candidate_forensics(by_rel["social_media/case7_metadata_stripped.png"], corpora_dir=tmp_path)
    assert f_stripped["integrity_ok"]
    assert "missing_exif" in f_stripped["flags"]

    # Case 5: editing software present
    f_manip = inspect_candidate_forensics(by_rel["dark_web/case5_manipulated.jpg"], corpora_dir=tmp_path)
    assert "editing_software_present" in f_manip["flags"]

    # Case 4: GPS present -> hidden by default, revealed only when include_raw_gps=True
    f_gps_hidden = inspect_candidate_forensics(
        by_rel["deep_web/case4_genuine.jpg"], corpora_dir=tmp_path, include_raw_gps=False
    )
    assert f_gps_hidden["gps_present"] is True
    assert f_gps_hidden["gps_raw_synthetic"] is None
    assert "hidden" in f_gps_hidden["gps_display"]

    f_gps_shown = inspect_candidate_forensics(
        by_rel["deep_web/case4_genuine.jpg"], corpora_dir=tmp_path, include_raw_gps=True
    )
    assert f_gps_shown["gps_raw_synthetic"] is not None
    assert f_gps_shown["gps_raw_synthetic"]["latitude"] is not None

    # Modified timestamp earlier than DateTimeOriginal + tampered stored SHA-256
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x010F] = "SIMULATED"
    exif[0x0110] = "SIM-CAM X1"
    exif[0x0132] = "2026:11:01 08:00:00"  # DateTime < DateTimeOriginal
    exif[0x8769] = {0x9003: "2026:11:10 12:00:00"}
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="JPEG", exif=exif.tobytes())
    bad_cand = {"rel": "mem.jpg", "sha256": "0" * 64, "source_category": "surface_web"}
    f_bad = inspect_candidate_forensics(bad_cand, raw_bytes=buf.getvalue(), corpora_dir=tmp_path)
    assert "modified_before_original" in f_bad["flags"]
    assert not f_bad["integrity_ok"] and "sha256_integrity_mismatch" in f_bad["flags"]


def test_evidence_package_manifest_hashes_and_simulated_report(tmp_path: Path) -> None:
    corpora = tmp_path / "corpora"
    db_path = tmp_path / "audit.db"
    seed_demo(corpora)
    qfp = fingerprint_bytes((corpora / "query" / "query.png").read_bytes())
    scan = run_search(qfp, load_sources(corpora), corpora)
    qualifying = [r for r in scan["results"] if r["qualifies"]]

    zip_bytes, summary = build_evidence_package(
        qualifying,
        detection_meta={"model_name": "test-model", "device": "cpu", "threshold": 50.0},
        scan_id="scan-123",
        corpora_dir=corpora,
        include_raw_gps=False,
        db_path=db_path,
    )
    assert hashlib.sha256(zip_bytes).hexdigest() == summary["package_sha256"]

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for required in (
            "manifest.json",
            "source_references.json",
            "forensics_metadata.json",
            "timestamps.json",
            "MODEL_LIMITATIONS.txt",
            "audit_ledger.json",
        ):
            assert required in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        for entry in manifest["files"]:
            actual_sha = hashlib.sha256(zf.read(entry["path"])).hexdigest()
            assert actual_sha == entry["sha256"]

    receipt = simulate_nccia_submission("alice", summary, consent_confirmed=True, db_path=db_path)
    assert receipt["simulated"] is True and receipt["transmitted_over_network"] is False
    assert verify_chain(db_path)["ok"]
    assert list_records(db_path)[-1]["event"] == "report"
