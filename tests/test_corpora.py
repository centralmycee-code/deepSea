"""Fast test for the deterministic SIMULATED corpora generator."""

from __future__ import annotations

import json
from pathlib import Path

from deepguard.corpora import CATEGORIES, generate_corpora


def test_corpora_deterministic_and_labelled(tmp_path: Path) -> None:
    counts = generate_corpora(tmp_path / "a", seed=7)
    generate_corpora(tmp_path / "b", seed=7)
    assert set(counts) == set(CATEGORIES)
    for cat in CATEGORIES:
        a = json.loads((tmp_path / "a" / cat / "metadata.json").read_text(encoding="utf-8"))
        b = json.loads((tmp_path / "b" / cat / "metadata.json").read_text(encoding="utf-8"))
        assert a == b and a["simulated"] and len(a["items"]) == 10
        assert all(i["label"] == "SIMULATED" and ("url" in i or "dataset_id" in i) for i in a["items"])
