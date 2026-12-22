"""Fast tests for the (single-process fallback) MPI search."""

from __future__ import annotations

from pathlib import Path

import pytest

from deepguard.search_mpi import (
    ScanSelectionError,
    evaluate,
    fingerprint_bytes,
    load_sources,
    run_search,
    select_candidates,
)
from deepguard.seeder import seed_demo


def test_search_finds_seeded_cases_and_separates_inaccessible(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    qfp = fingerprint_bytes((tmp_path / "query" / "query.png").read_bytes())
    sources = load_sources(tmp_path)
    res = run_search(qfp, sources, tmp_path, inaccessible=["dark_web"], repeat=2)
    by_rel = {r["rel"]: r for r in res["results"]}
    assert by_rel["surface_web/case1_exact_copy.png"]["exact_sha256"]
    assert by_rel["social_media/case2_near_copy.jpg"]["status"] == "match"
    assert by_rel["dark_web/case5_manipulated.jpg"]["status"] == "inaccessible"
    assert len(res["results"]) == len(sources)  # repeat deduplicated
    ev = evaluate(res, tmp_path)
    assert ev["query_key"] == "query_a" and ev["fn"] == 0
    assert ev["true_matches_in_inaccessible_sources"] == ["dark_web/case5_manipulated.jpg"]


def test_custom_scan_validation(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    sources = load_sources(tmp_path)
    with pytest.raises(ScanSelectionError):
        select_candidates(sources, "custom", [], [])
    with pytest.raises(ScanSelectionError):
        select_candidates(sources, "custom", ["not_a_category"], [])
    chosen = select_candidates(sources, "custom", ["deep_web"], ["surface_web/img_00.png"])
    assert {s["source_category"] for s in chosen} == {"deep_web", "surface_web"}


def test_remote_url_scatter_separate_io_timing(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    qraw = (tmp_path / "query" / "query.png").read_bytes()
    qfp = fingerprint_bytes(qraw)
    remote_cands = [
        {
            "rel": "live_openverse/ov_exact",
            "source_category": "live_openverse",
            "source_label": "LIVE (public licensed images)",
            "simulated": False,
            "is_remote": True,
            "fetch_kind": "openverse",
            "fetch_url": "https://api.openverse.org/thumb/1",
            "ref_type": "url",
            "source_ref": "https://example.org/photo/1",
            "collected_at": "2026-12-22T00:00:00+00:00",
        },
        {
            "rel": "live_openverse/ov_down",
            "source_category": "live_openverse",
            "source_label": "LIVE (public licensed images)",
            "simulated": False,
            "is_remote": True,
            "fetch_kind": "openverse",
            "fetch_url": "https://api.openverse.org/thumb/down",
            "ref_type": "url",
            "source_ref": "https://example.org/photo/down",
            "collected_at": "2026-12-22T00:00:00+00:00",
        },
    ]

    def _fake_fetcher(task: dict) -> dict:
        if task["u"].endswith("/1"):
            return {"ok": True, "sha256": qfp["sha256"], "phash64": qfp["phash64"]}
        return {"ok": False, "reason": "HTTP 503"}

    res = run_search(qfp, remote_cands, tmp_path, remote_fetcher=_fake_fetcher)
    assert res["timing"]["remote_url_items_processed"] == 2
    assert res["timing"]["local_items_processed"] == 0
    assert res["timing"]["max_remote_io_s"] >= 0.0
    by_rel = {r["rel"]: r for r in res["results"]}
    assert by_rel["live_openverse/ov_exact"]["status"] == "match"
    assert by_rel["live_openverse/ov_down"]["status"] == "inaccessible"
