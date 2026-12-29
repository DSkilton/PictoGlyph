from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.language import main
from app.main import app
from app.services.language_embedding import ImageSample, InvalidImage, embed_image, read_sample
from app.services.language_index import LanguageIndex
from app.services.language_store import IndexMetadata, LanguageModel

ENDPOINT = "/predict/language"


def image(root, name, intensity):
    path = root / name
    Image.new("L", (32, 64), intensity).save(path)
    return str(path)


@pytest.fixture
def examples(tmp_path):
    return [(15, 1, image(tmp_path, "dark.png", 0)), (14, 1, image(tmp_path, "gray.png", 20)),
            (12, 2, image(tmp_path, "white.png", 255))]


@pytest.fixture
def client(tmp_path, examples, monkeypatch):
    monkeypatch.delenv("PICTOGLYPH_LANGUAGE_INDEX", raising=False)
    index, skipped = LanguageIndex.build(examples, tmp_path)
    metadata = IndexMetadata(version="language-knn-" + "a" * 32, created_at=datetime.now(timezone.utc),
                             neighbours=3, samples=3, skipped=skipped, sha256="b" * 64)
    with TestClient(app) as test_client:
        app.state.language_model = LanguageModel(10, metadata, index, tmp_path)
        yield test_client


def test_real_embedding_transparency_shape_and_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "alpha.png"
    rgba = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    rgba.putpixel((0, 0), (0, 0, 0, 255))
    rgba.putpixel((1, 0), (128, 128, 128, 255))
    rgba.save(path)
    vector = embed_image(str(path))
    assert vector.shape == (256,) and vector.dtype == np.float32
    np.testing.assert_allclose(vector[:3], [0, 128 / 255, 1])
    monkeypatch.setattr("sys.argv", ["language", "embed", str(path)])
    main()
    assert "shape=(256,) values=[0.0, 0.501" in capsys.readouterr().out


def test_missing_invalid_and_large_images(tmp_path):
    path = tmp_path / "invalid.png"
    with pytest.raises(FileNotFoundError, match="not found"):
        embed_image(str(path))
    path.write_bytes(b"broken")
    with pytest.raises(InvalidImage, match="decode"):
        embed_image(str(path))
    Image.new("L", (2000, 2001)).save(path)
    with pytest.raises(InvalidImage, match="megapixels"):
        embed_image(str(path))


def test_held_out_language_vote_distances_and_limit(client, tmp_path):
    query = image(tmp_path, "query.png", 10)
    result = client.post(ENDPOINT, json={"image_path": query})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["model_version_id"] == 10
    assert body["model_version"] == "language-knn-" + "a" * 32
    best, other = body["candidates"]
    assert best == {"language_id": 1, "score": pytest.approx(0.98), "distance": pytest.approx(10 / 255),
                    "symbol_ids": [14, 15]}
    assert other == {"language_id": 2, "score": pytest.approx(0.02), "distance": pytest.approx(245 / 255),
                     "symbol_ids": [12]}
    assert client.post(ENDPOINT, json={"image_path": "query.png", "top_k": 1}).json()["candidates"] == [best]


def test_neighbour_limit_and_ties_are_deterministic(tmp_path, examples):
    index, _ = LanguageIndex.build(reversed(examples), tmp_path)
    query = read_sample(image(tmp_path, "query.png", 10))
    assert index.rank(query, None, 1, 3)[0].symbol_ids == [14]
    opposite = ImageSample(np.full(256, 0.5, dtype=np.float32), "1" * 64)
    tie = index.rank(opposite, 14, 3, 3)
    assert [c.language_id for c in tie] == [1, 2]
    assert [c.score for c in tie] == [0.5, 0.5]


def test_excludes_symbol_and_exact_query_copy(client, tmp_path):
    (tmp_path / "copy.png").write_bytes((tmp_path / "dark.png").read_bytes())
    candidates = client.post(ENDPOINT, json={"image_path": "copy.png", "symbol_id": 14}).json()["candidates"]
    assert len(candidates) == 1
    assert candidates[0]["symbol_ids"] == [12]


def test_training_duplicates_and_invalid_paths(tmp_path, examples):
    rows = examples + [(16, 1, "dark.png"), (17, 3, "missing.png")]
    index, skipped = LanguageIndex.build(rows, tmp_path)
    assert len(index.symbol_ids) == 3
    assert skipped == {"invalid": 1, "duplicate": 1}
    with pytest.raises(ValueError, match="Conflicting"):
        LanguageIndex.build(examples + [(18, 2, "dark.png")], tmp_path)
    with pytest.raises(ValueError, match="No readable"):
        LanguageIndex.build([(17, 3, "missing.png")], tmp_path)


def test_empty_neighbourhood_returns_conflict(client, examples, tmp_path):
    index, _ = LanguageIndex.build(examples[:1], tmp_path)
    metadata = app.state.language_model.metadata.model_copy(update={"samples": 1})
    app.state.language_model = LanguageModel(10, metadata, index, tmp_path)
    response = client.post(ENDPOINT, json={"image_path": "dark.png"})
    assert response.status_code == 409
    assert "independent" in response.json()["detail"]


@pytest.mark.parametrize("payload", [
    {}, {"image_path": " "}, {"image_path": "dark.png", "top_k": 0},
    {"image_path": "dark.png", "top_k": 51}, {"image_path": "dark.png", "top_k": True},
    {"image_path": "dark.png", "symbol_id": -1}, {"image_path": "dark.png", "language_id": 1},
])
def test_request_validation(client, payload):
    assert client.post(ENDPOINT, json=payload).status_code == 422


def test_path_errors_do_not_disclose_server_files(client, tmp_path):
    (tmp_path / "broken").write_bytes(b"bad")
    (tmp_path / "link").symlink_to(tmp_path.parent)
    for path, status in [("broken", 422), ("../outside", 422), ("link/file", 422), ("missing", 404), ("\x00", 422)]:
        response = client.post(ENDPOINT, json={"image_path": path})
        assert response.status_code == status
        assert response.json()["detail"]
        assert str(tmp_path) not in response.text


@pytest.mark.parametrize("configured", [True, False])
def test_unavailable_index_leaves_health_and_processing_routes_available(monkeypatch, tmp_path, configured):
    monkeypatch.delenv("PICTOGLYPH_LANGUAGE_INDEX", raising=False)
    if configured:
        monkeypatch.setenv("PICTOGLYPH_LANGUAGE_INDEX", str(tmp_path))
        monkeypatch.setenv("PICTOGLYPH_IMAGE_STORAGE_ROOT", str(tmp_path))
        monkeypatch.setenv("PICTOGLYPH_LANGUAGE_DSN", "dbname=unused")
    with TestClient(app) as test_client:
        assert test_client.get("/health").json() == {"status": "ok"}
        assert "/v1/process" in test_client.get("/openapi.json").json()["paths"]
        assert test_client.post(ENDPOINT, json={"image_path": "dark.png"}).status_code == 503


def test_cli_requires_explicit_training_scope(monkeypatch):
    monkeypatch.setattr("sys.argv", ["language", "train"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
