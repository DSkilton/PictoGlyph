from copy import deepcopy
from math import nan

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.similarity import router
from app.schemas.symbol_similarity import BASELINE_PREPROCESSING
from app.services.similarity_strategies import CosineSimilarityStrategy

app = FastAPI()
app.include_router(router)
client = TestClient(app)
strategy = CosineSimilarityStrategy()


def record(symbol_id, vector, **changes):
    result = dict(symbolId=symbol_id, embeddingId=symbol_id, symbolCode=f"S{symbol_id}", inputChecksum=f"{symbol_id:064x}", modelName="siglip2", modelVersion="google/siglip2-base-patch16-naflex", modelProfile="SIGLIP_BASELINE_V1", embeddingDimension=len(vector), preprocessing=deepcopy(BASELINE_PREPROCESSING), embedding=vector)
    result.update(changes)
    return result


def search(candidates, query=None, limit=10):
    return client.post("/symbols/1/similar", json=dict(query=query or record(1, [1, 0]), candidates=candidates, limit=limit))


@pytest.mark.parametrize("first,second,expected", [([1, 2], [1, 2], 1), ([1, 0], [0, 1], 0), ([1, 2], [-1, -2], -1), ([1e308, 1e308], [1e-308, 1e-308], 1)])
def test_cosine(first, second, expected):
    assert strategy.calculate(first, second) == pytest.approx(expected)


@pytest.mark.parametrize("first,second", [([], []), ([1], [1, 2]), ([0, 0], [1, 0]), ([nan, 1], [1, 0])])
def test_invalid_vectors(first, second):
    with pytest.raises(ValueError):
        strategy.calculate(first, second)


def test_real_ranking_and_provenance():
    response = search([record(4, [-1, 0]), record(3, [0, 1]), record(2, [1, 1])])
    assert response.status_code == 200, response.text
    body = response.json()
    assert [row["symbolId"] for row in body["matches"]] == [2, 3, 4]
    assert [row["rank"] for row in body["matches"]] == [1, 2, 3]
    assert body["queryEmbeddingId"] == 1
    assert body["matches"][0]["embeddingId"] == 2
    assert body["matches"][0]["similarity"] == pytest.approx(2 ** -0.5)
    assert body["comparedSymbols"] == 3


def test_exclusions_and_latest_embedding():
    result = search([record(1, [1, 0]), record(2, [1, 0], inputChecksum="0" * 63 + "1"), record(3, [1, 0], modelVersion="mock-v1"), record(4, [1, 0], preprocessing={}), record(5, [0, 0]), record(6, [1, 1], embeddingId=60), record(6, [1, 0], embeddingId=61), record(7, [1, 0], inputChecksum=f"{6:064x}"), record(8, [1, 0, 0])])
    assert result.status_code == 200, result.text
    body = result.json()
    assert [item["embeddingId"] for item in body["matches"]] == [61]
    assert body["excluded"] == dict(self=1, queryDuplicate=1, incompatible=3, invalidVector=1, olderEmbedding=1, duplicateImage=1)
    assert body["comparedSymbols"] == 2
    assert body["uniqueImages"] == 1


def test_deterministic_tie_and_limit():
    candidates = [record(3, [1, 1]), record(2, [1, 1])]
    assert search(candidates, limit=1).json()["matches"][0]["symbolId"] == 2
    assert search(list(reversed(candidates)), limit=1).json() == search(candidates, limit=1).json()


def test_no_candidates_is_not_a_mock():
    response = search([])
    assert response.status_code == 200
    assert response.json()["matches"] == []


@pytest.mark.parametrize("query", [record(2, [1, 0]), record(1, [0, 0]), record(1, [1, 0], modelVersion="mock-v1"), record(1, [1, 0], embeddingDimension=3)])
def test_invalid_query_returns_422(query):
    assert search([], query=query).status_code == 422


def test_old_bodyless_call_fails_closed():
    assert client.post("/symbols/1/similar").status_code == 422


def test_duplicate_embedding_ids_rejected():
    assert search([record(2, [1, 0]), record(3, [0, 1], embeddingId=2)]).status_code == 422


def test_query_embedding_id_conflict():
    assert search([record(2, [1, 0], embeddingId=1)]).status_code == 422


def test_latest_invalid_candidate_does_not_fall_back_to_older_vector():
    response = search([record(2, [1, 0], embeddingId=20), record(2, [0, 0], embeddingId=21)])
    assert response.status_code == 200
    assert response.json()["matches"] == []
    assert response.json()["excluded"] == {"invalidVector": 1, "olderEmbedding": 1}
