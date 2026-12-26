from pathlib import Path
from types import SimpleNamespace

from pictoglyphml.training.queue.embedding_workload import EmbeddingWorkload
from pictoglyphml.training.queue.integrity import digest


def test_projection_policy_is_fingerprinted():
    repo = Path(__file__).resolve().parents[4]
    relative = 'pictoglyphml/analysis/umap_policy.py'
    snapshot = EmbeddingWorkload(SimpleNamespace(repository=repo)).snapshot()
    assert snapshot[relative] == digest(repo / relative)
