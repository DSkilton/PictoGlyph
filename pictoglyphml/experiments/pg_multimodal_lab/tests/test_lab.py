import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pictoglyphml.experiments.pg_multimodal_lab import data, experiments, sequence
from pictoglyphml.experiments.pg_multimodal_lab.__main__ import main, fingerprint
from pictoglyphml.experiments.pg_multimodal_lab.adapter import adapt
from pictoglyphml.experiments.pg_multimodal_lab.graph_viewer import cohort_graph, render, sqlite_graph
from pictoglyphml.experiments.pg_multimodal_lab.metrics import ranking, summary, shuffled_indices
from pictoglyphml.experiments.pg_multimodal_lab.plan import build


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows, vectors = [], []
    rng = np.random.default_rng(51)
    for g in range(13):
        for p in range(4):
            idx = g * 4 + p
            label = (p + g % 3) % 4
            source = "museumA" if g % 2 else "museumB"
            script = "alpha" if g % 3 else "beta"
            id = f"obs-{idx}"
            image = np.full((24, 24), 255, dtype=np.uint8)
            image[2+label:14+label, 4+label:7+label] = 10
            image[20, idx % 24] = idx
            path = image_root / f"{id}.png"
            Image.fromarray(image).save(path)
            partition = "train" if g < 8 else "validation" if g < 12 else "test"
            rows.append({"id": id, "image_path": path.name, "sha256": data.digest(path), "group": f"artefact-{g}", "partition": partition, "training_approved": "false" if partition == "test" else "true", "source": source, "script": script, "label": str(label), "unit": "occurrence", "text": f"sign{label} phrase{g%3} example{p}", "text_evidence": "synthetic test", "sequence_id": f"seq-{g}", "position": str(p), "sequence_evidence": "synthetic test", "parallel_id": f"parallel-{g%3}-{p}", "parallel_evidence": "synthetic test", "region": f"region-{g%3}", "material": f"material-{g%2}", "style": str(g%3), "date_min": str(-500+g*50), "date_max": str(-490+g*50), "language": script, "damage": str(p%2)})
            if partition != "test":
                vectors.append(np.eye(4)[label].tolist() + rng.normal(0, .1, 4).tolist())
    manifest = root / "manifest.csv"
    data.write_rows(manifest, rows)
    cache = tmp_path / "vectors.npz"
    np.savez(cache, ids=np.array([r["id"] for r in rows if r["partition"] != "test"]), vectors=np.array(vectors))
    config = {"manifest": str(manifest), "manifest_sha256": data.digest(manifest), "image_root": str(image_root), "views": {"crop": {"path": str(cache), "sha256": data.digest(cache), "profile": "synthetic", "uses_target_labels": False}}, "seeds": [17], "max_train": 64, "max_validation": 64, "max_pairs": 128, "permutations": 4, "cpu_threads": 2}
    return config, rows


def test_manifest_and_reserved_cache(fixture, tmp_path):
    config, rows = fixture
    cohort = data.Cohort.create(config)
    assert len(cohort.train) == 32 and len(cohort.val) == 16 and len(cohort.reserved) == 4
    assert data.load_view(config, "crop", cohort).shape == (48, 8)
    assert data.pixels(config, cohort).shape == (48, 256)
    cache = tmp_path / "bad.npz"
    np.savez(cache, ids=np.array([r["id"] for r in rows]), vectors=np.ones((len(rows), 2)))
    config["views"]["crop"].update(path=str(cache), sha256=data.digest(cache))
    with pytest.raises(ValueError, match="reserved ID"):
        data.load_view(config, "crop", cohort)


def test_manifest_leakage(fixture, tmp_path):
    config, rows = fixture
    rows[-1]["group"] = rows[0]["group"]
    path = tmp_path / "leak.csv"
    data.write_rows(path, rows)
    with pytest.raises(ValueError, match="Cross-partition"):
        data.load_manifest(path, data.digest(path))


def test_sequence_context_excludes_target_and_gaps(fixture):
    config, _ = fixture
    cohort = data.Cohort.create(config, subset="sequence")
    ctx = sequence.examples(cohort.train, 1, "masked")
    assert ctx[0][0] == "" and ctx[0][1] == cohort.train[1]["label"]
    assert ctx[3][1] == ""
    assert sequence.examples(cohort.train, 2, "causal")[0] == ("", "")
    rows = [cohort.train[0], cohort.train[2]]
    assert sequence.examples(rows, 1, "masked")[0] == ("", "")


def test_alignment_geometry_visual_graph_transfer(fixture, tmp_path):
    config, _ = fixture
    jobs = build(config)
    for family in ("visual", "alignment", "geometry", "graph", "transfer", "cluster", "sequence"):
        job = next(j for j in jobs if j["family"] == family and ("views" not in j or j["views"] == ["crop"]) and j.get("method", "ridge") in ("ridge", "unigram") and j.get("control", "real") == "real")
        cohort = data.Cohort.create(config, job["split"], job["subset"])
        target = tmp_path / family
        target.mkdir()
        result = experiments.dispatch(config, cohort, job, target)
        assert result["metrics"] or result["diagnostics"]
        json.dumps(result, allow_nan=False)


def test_graph_html_and_snapshot(fixture, tmp_path):
    config, _ = fixture
    graph = cohort_graph(data.Cohort.create(config), 20)
    assert all(n["id"] not in {"occurrence:obs-48", "occurrence:obs-49"} for n in graph["nodes"])
    assert all(e["evidence"] for e in graph["edges"])
    graph["title"] = "</script><script>alert(1)</script>"
    render(graph, tmp_path / "viewer")
    html = (tmp_path / "viewer/index.html").read_text()
    assert "</script><script>alert(1)" not in html
    assert "Focus selected" in html
    db = tmp_path / "graph.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE n(id TEXT, title TEXT, kind TEXT); CREATE TABLE e(src TEXT,dst TEXT,rel TEXT, evidence TEXT); INSERT INTO n VALUES('a','A','sign'),('b','B','artefact'); INSERT INTO e VALUES('a','b','observed','source');")
    spec = {"nodes": {"table":"n","id":"id","label":"title","type":"kind"}, "edges":{"table":"e","source":"src","target":"dst","type":"rel","evidence":"evidence"}}
    before = data.digest(db)
    actual = sqlite_graph(db, before, spec, 10)
    assert len(actual["edges"]) == 1 and len(actual["nodes"]) == 2
    assert data.digest(db) == before
    spec["nodes"]["table"] = "n; DROP TABLE e;"
    with pytest.raises(ValueError):
        sqlite_graph(db, before, spec, 10)


def test_adapter(fixture, tmp_path):
    config, rows = fixture
    context = tmp_path / "context.csv"
    data.write_rows(context, [{"id": r["id"], "sha256": r["sha256"], "text": r["text"], "reviewer": "synthetic fixture", "evidence": "synthetic fixture"} for r in rows if r["partition"] != "test"])
    output = tmp_path / "new/manifest.csv"
    result = adapt(config["manifest"], config["manifest_sha256"], context, data.digest(context), output)
    assert result == data.digest(output)
    with pytest.raises(FileExistsError):
        adapt(config["manifest"], config["manifest_sha256"], context, data.digest(context), output)
    assert output.exists()


def test_group_aware_ranking_and_permutation(fixture):
    config, _ = fixture
    cohort = data.Cohort.create(config)
    perm = shuffled_indices(cohort.train, 17)
    assert all(cohort.train[i]["source"] == cohort.train[j]["source"] for i, j in enumerate(perm))
    a = np.eye(len(cohort.val))
    details = ranking(a, a, cohort.val, cohort.val, "id", False)
    assert summary(details)["top1"] == 1
    assert summary(ranking(a, a, cohort.val, cohort.val, "id", True))["support"] == 0


def test_neural_smoke(fixture):
    pytest.importorskip("torch")
    from pictoglyphml.experiments.pg_multimodal_lab.neural import contrastive
    config, _ = fixture
    config["epochs"] = 1
    a, b = np.ones((8, 5), dtype=np.float32), np.ones((8, 3), dtype=np.float32)
    left, right = contrastive(a, b, a, b, config, 17)
    assert left.shape == right.shape == (8, 64)
    cohort = data.Cohort.create(config, subset="sequence")
    job = {"radius": 1, "mode": "masked", "method": "transformer", "seed": 17}
    assert len(sequence.run(cohort, job, config)) == len(cohort.val)


def test_cli_queue_resume(fixture, tmp_path, monkeypatch):
    config, _ = fixture
    c = tmp_path / "config.json"
    c.write_text(json.dumps(config))
    out = tmp_path / "run"
    argv = ["pg", "run", "--config", str(c), "--output", str(out), "--family", "visual", "--limit", "1"]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert json.loads((out/"pgx-00001/status.json").read_text())["status"] == "COMPLETE"
    monkeypatch.setattr("sys.argv", argv + ["--resume"])
    main()
    assert len(list(out.glob("pgx-*/status.json"))) == 2
    config["max_train"] = 20
    c.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Plan/config/code changed"):
        main()


def test_visual_neighbour_target_exclusion_and_decode(fixture, tmp_path):
    config, _ = fixture
    cohort = data.Cohort.create(config, subset="sequence")
    vectors = data.load_view(config, "crop", cohort)
    a, b = cohort.split(vectors)
    contexts = sequence.image_context(cohort.val, b, 2, "masked")
    changed = b.copy()
    changed[0] = 10000
    after = sequence.image_context(cohort.val, changed, 2, "masked")
    np.testing.assert_array_equal(contexts[0], after[0])
    assert not np.array_equal(contexts[1], after[1])
    job = {"radius": 2, "mode": "masked", "control": "real", "seed": 17, "text_weight": 0.}
    assert len(sequence.visual_neighbour_run(cohort, job, (a, b))) == len(b)
    for weight in (0., .5):
        result, rows, segments = sequence.decode_run(cohort, {"radius": 2, "lm_weight": weight, "seed": 17}, (a, b), config)
        assert len(rows) == len(b) and len(segments) == 4
        assert not result["oracle_previous_tokens_used"]
        assert 0 <= result["sign_error_rate"] <= 1


def test_existing_kg_schema_search(tmp_path):
    from pictoglyphml.experiments.pg_multimodal_lab.graph_viewer import PICTOGLYPH_SCHEMA
    db = tmp_path / "existing.sqlite"
    with sqlite3.connect(db) as conn:
        conn.executescript("CREATE TABLE node(id TEXT PRIMARY KEY,kind TEXT,properties TEXT); CREATE TABLE edge(id TEXT PRIMARY KEY,source TEXT,relation TEXT,target TEXT,properties TEXT);")
        conn.executemany("INSERT INTO node VALUES(?,?,?)", [("p","Prediction", '{"record_id":"crop-7"}'),("l","PublisherLabel",'{"label":"Gardiner A1"}'),("a","Manuscript",'{"group":"artefact-9"}')])
        conn.executemany("INSERT INTO edge VALUES(?,?,?,?,?)",[("1","p","PREDICTED_AS","l",'{"confidence":0.5}'),("2","l","OCCURS_IN","a",'{}')])
    actual = sqlite_graph(db, data.digest(db), PICTOGLYPH_SCHEMA, 10, search="gardiner", relation="PREDICTED_AS")
    assert {n["label"] for n in actual["nodes"]} == {"crop-7", "Gardiner A1"}
    assert actual["edges"][0]["status"] == "model_candidate"
