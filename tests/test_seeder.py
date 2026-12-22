"""Fast tests for the deterministic demo seeder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepguard.corpora import CATEGORIES
from deepguard.seeder import seed_demo


def _digest_tree(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_seeder_deterministic(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    first = _digest_tree(tmp_path)
    seed_demo(tmp_path)
    assert _digest_tree(tmp_path) == first


def test_ground_truth_complete(tmp_path: Path) -> None:
    seed_demo(tmp_path)
    gt = json.loads((tmp_path / "ground_truth.json").read_text(encoding="utf-8"))
    on_disk = {p.relative_to(tmp_path).as_posix() for c in CATEGORIES
               for p in (tmp_path / c).iterdir() if p.name != "metadata.json"}
    assert on_disk == set(gt["files"])
    assert {e["case_no"] for e in gt["files"].values()} == {1, 2, 3, 4, 5, 7}
    assert not any(e["match"]["query_b_nomatch"] for e in gt["files"].values())
    assert gt["files"]["surface_web/case1_exact_copy.png"]["sha256"] == gt["queries"]["query_a"]["sha256"]
