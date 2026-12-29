import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.language_store import LanguageStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    dsn = os.environ.get("PICTOGLYPH_TEST_LANGUAGE_DSN")
    if not dsn:
        pytest.skip("Set PICTOGLYPH_TEST_LANGUAGE_DSN to a disposable PostgreSQL database")
    import psycopg
    from psycopg.conninfo import make_conninfo

    schema = f"language_test_{uuid4().hex}"
    monkeypatch.setenv("PICTOGLYPH_LANGUAGE_DSN", make_conninfo(dsn, options=f"-csearch_path={schema}"))
    monkeypatch.setenv("PICTOGLYPH_LANGUAGE_INDEX", str(tmp_path / "index"))
    monkeypatch.setenv("PICTOGLYPH_IMAGE_STORAGE_ROOT", str(tmp_path))
    for name, level in [("dark", 0), ("light", 200), ("query", 20)]:
        Image.new("L", (16, 16), level).save(tmp_path / f"{name}.png")
    with psycopg.connect(dsn, autocommit=True) as db:
        db.execute(f"CREATE SCHEMA {schema}")
        try:
            db.execute(f"SET search_path TO {schema}")
            db.execute("CREATE TABLE language (id bigint PRIMARY KEY, script_name text)")
            db.execute("CREATE TABLE symbol (id bigint PRIMARY KEY, language_id bigint REFERENCES language, image_path text)")
            db.execute("""CREATE TABLE model_version (
                id bigserial PRIMARY KEY, version text UNIQUE NOT NULL, created_at timestamptz NOT NULL, notes jsonb
            )""")
            db.execute("INSERT INTO language VALUES (41, 'shared script'), (42, 'shared script')")
            db.execute("""INSERT INTO symbol VALUES (1, 41, 'dark.png'), (2, 42, 'light.png'),
                        (3, NULL, 'query.png'), (4, 41, 'missing.png'), (5, 41, '')""")
            yield LanguageStore.configured()
        finally:
            db.execute(f"DROP SCHEMA {schema} CASCADE")


def run(*args):
    result = subprocess.run([sys.executable, "-m", "app.language", *args], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_cli_registration_and_restart_without_training_files(store):
    metadata = run("train", "--all-labelled", "--neighbours", "2")
    assert metadata["skipped"] == {"invalid": 1, "duplicate": 0}
    assert metadata["samples"] == 2
    with store.connect() as db:
        row = db.execute("SELECT id, version, notes FROM model_version").fetchone()
    assert row[1:] == (metadata["version"], metadata)
    query = run("predict", "query.png")
    assert query["model_version_id"] == row[0]
    assert query["model_version"] == row[1]
    assert [item["language_id"] for item in query["candidates"]] == [41, 42]
    assert query["candidates"][0]["score"] == pytest.approx(0.9)
    with TestClient(app) as first:
        assert first.post("/predict/language", json={"image_path": "query.png"}).json() == query
    (store.image_root / "dark.png").unlink()
    (store.image_root / "light.png").unlink()
    with TestClient(app) as restarted:
        assert restarted.post("/predict/language", json={"image_path": "query.png"}).json() == query
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM model_version").fetchone() == (1,)


def test_rejects_a_modified_index_and_mismatched_registration(store):
    model = store.train()
    archive = store.directory / f"{model.metadata.version}.npz"
    archive.write_bytes(archive.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="checksum"):
        store.load()
    next_version = store.train()
    assert next_version.model_version_id != model.model_version_id
    assert store.load().model_version_id == next_version.model_version_id
    with store.connect() as db:
        db.execute("UPDATE model_version SET notes = '{}' WHERE id = %s", (next_version.model_version_id,))
    with pytest.raises(ValueError, match="registered"):
        store.load()


def test_failed_registration_keeps_previous_index(store):
    model = store.train()
    with store.connect() as db:
        db.execute("ALTER TABLE model_version ADD CONSTRAINT reject_insert CHECK (id = 1)")
    import psycopg
    with pytest.raises(psycopg.errors.CheckViolation):
        store.train()
    assert store.load().model_version_id == model.model_version_id
    assert len(list(store.directory.glob("*.npz"))) == 1


def test_explicit_training_selection_excludes_other_labelled_rows(store):
    ids = store.image_root / "train.txt"
    ids.write_text("1\n", encoding="utf-8")
    metadata = run("train", "--train-ids", str(ids))
    assert metadata["selection"] == "explicit-symbols"
    assert metadata["samples"] == 1
    assert store.load().index.symbol_ids.tolist() == [1]
    for invalid in [[], [0], [1, 1], [3], [1, 4], [8]]:
        with pytest.raises(ValueError):
            store.train(train_ids=invalid)
    assert store.load().metadata.version == metadata["version"]
