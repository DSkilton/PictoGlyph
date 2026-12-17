import hashlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from pictoglyphml.configuration import ingestion, learning
from pictoglyphml.embeddings.profile import frozen_profile, shared_source_fingerprints
from pictoglyphml.embeddings.validation import valid_unit_vectors
from pictoglyphml.operations.dependency_audit import audit, find_cycles
from pictoglyphml.training.queue.embedding_workload import EmbeddingWorkload
from pictoglyphml.training.queue.registry import TrainerRegistry


@pytest.mark.parametrize('name', ['observation_embeddings', 'multiscript_embeddings', 'eligible_embedding_queue'])
def test_legacy_import_is_same_module(name):
    assert importlib.import_module(f'pictoglyphml.experiments.{name}') is importlib.import_module(f'pictoglyphml.embeddings.{name}')


def test_configuration_aliases_and_values():
    assert importlib.import_module('pictoglyphml.experiments.learning_constants') is learning
    assert importlib.import_module('pictoglyphml.experiments.ingestion_constants') is ingestion
    assert (learning.DEFAULT_SEED, learning.DEFAULT_BATCH_SIZE, ingestion.SIGLIP_EMBEDDING_DIMENSION) == (17, 32, 768)


@pytest.mark.parametrize('vectors,rows,dimension,expected', [(np.eye(2),2,2,True),(np.eye(2),2,None,True),(np.eye(2),1,2,False),(np.eye(2),2,3,False),(np.array([1.,0.]),1,2,False),(np.zeros((2,2)),2,2,False),(np.array([[np.nan,1.]]),1,2,False),(np.array([[np.inf,1.]]),1,2,False),(np.array([[1.00005,0.]]),1,2,True),(np.array([[1.001,0.]]),1,2,False)])
def test_vector_validation(vectors, rows, dimension, expected):
    before = vectors.copy()
    assert valid_unit_vectors(vectors, rows, dimension) is expected
    np.testing.assert_array_equal(vectors, before)


def test_profile_matches_existing_contract(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(__version__='fixture'))
    encoder = SimpleNamespace(device=torch.device('cpu'), model=torch.nn.Linear(2,2))
    source = tmp_path / 'encoder.py'
    source.write_text('fixture')
    expected = {'model':'model','revision':'rev','device':'cpu','hardware':'cpu','dtype':'torch.float32','torch':str(torch.__version__),'transformers':'fixture','numpy':np.__version__,'pillow':Image.__version__,'encoder_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    assert frozen_profile(encoder,'model','rev',source) == expected


def test_source_fingerprints_cover_relocated_dependencies():
    repo = Path(__file__).resolve().parents[3]
    config = SimpleNamespace(repository=repo)
    profile = EmbeddingWorkload(config).snapshot()
    for name, sha in shared_source_fingerprints().items():
        assert profile[f'pictoglyphml/{name}'] == sha
    trainers = TrainerRegistry(config)
    for kind in ('visual','specialist'):
        assert 'pictoglyphml/configuration/learning.py' in trainers.snapshot(kind)


def test_cycles():
    assert find_cycles({'a':{'b'},'b':{'a','c'},'c':set()}) == [['a','b']]


def test_static_audit(tmp_path):
    package = tmp_path/'fixture'
    package.mkdir()
    (package/'one.py').write_text('from . import two\n')
    (package/'two.py').write_text('from . import one\n')
    (package/'three.py').write_text('def later():\n    from . import one\n')
    result = audit(package)
    assert result['modules'] == 3
    assert result['resolved_internal_import_edges'] == 3
    assert result['direct_import_cycles'] == [['fixture.one','fixture.two']]
