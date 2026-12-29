import json
import re
from pathlib import Path

import pytest

from pictoglyphml.research.discovery import CATALOGUE, load_candidates


def test_sampling_groups_and_script_registry():
    records = load_candidates()
    groups = {group: {r["script"] for r in records if r["group"] == group}
              for group in ("modern-control", "historical-control", "ancient-target")}
    assert groups == {
        "modern-control": {"bengali", "greek", "arabic", "han", "hiragana", "katakana"},
        "historical-control": {"coptic", "latin"},
        "ancient-target": {"egyptian-hieroglyphic", "egyptian-hieratic", "demotic", "maya", "cuneiform"},
    }
    sql = Path(__file__).resolve().parents[3] / "pictoglyphapi" / "sql"
    seeds = [sql / "001_observation_foundation.sql", sql / "002_review_script_catalogue.sql"]
    keys = {key for seed in seeds for key in re.findall(r"\('([a-z][a-z-]+)',", seed.read_text(encoding="utf-8"))}
    assert {row["script"] for row in records} - keys == {"demotic", "coptic"}


def test_many_to_many_links_and_evidence():
    rows = load_candidates()
    assert len(rows) == 14
    assert {row["language"] for row in rows if row["script"] == "han"} == {"japanese", "mandarin"}
    assert {row["script"] for row in rows if row["language"] == "japanese"} == {"han", "hiragana", "katakana"}
    assert {row["script"] for row in rows if row["language"] == "egyptian"} == {"egyptian-hieratic", "egyptian-hieroglyphic"}
    assert all(row["sources"] and all(url.startswith("https://") for url in row["sources"].values()) for row in rows)
    assert [(row["script"], row["confidence"]) for row in rows if row["evidence_status"] == "hypothesis"] == [("maya", "low")]


@pytest.mark.parametrize("changes", [
    {"region": " "}, {"evidence_status": "confirmed"}, {"evidence_status": "hypothesis"},
    {"confidence": "high"}, {"sources": []}, {"sources": ["missing"]}, {"script": "unknown"},
    {"sample_years": [1500, 1300]}, {"sample_years": [0, 100]}, {"sample_years": [True, 2025]},
    {"group": "unknown"}, {"training_label": True},
])
def test_invalid_candidates_are_rejected(tmp_path, changes):
    data = json.loads(CATALOGUE.read_bytes())
    data["candidates"][0].update(changes)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_candidates(path)


def test_duplicate_relationships_are_rejected(tmp_path):
    data = json.loads(CATALOGUE.read_bytes())
    data["candidates"].append(data["candidates"][0])
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_candidates(path)
