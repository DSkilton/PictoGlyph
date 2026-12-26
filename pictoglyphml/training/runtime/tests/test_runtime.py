import hashlib

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from pictoglyphml.training.runtime.cache import build_cache, ImageCache, encode_pixels, restore_pixels
from pictoglyphml.training.runtime.loading import EpochSampler, LoaderSettings, make_loader
from pictoglyphml.training.runtime.devices import allocate, select_devices, exclusive_session
from pictoglyphml.training.runtime.cross_validation import train_task
from pictoglyphml.training.visual_research.data import GlyphDataset
from pictoglyphml.training.queue.resource_manager import ResourceBusy


@pytest.fixture
def fixture(tmp_path):
    rows = []
    for i in range(8):
        path = tmp_path / f'{i}.png'
        Image.new('RGBA', (20+i, 17), (i*20, 70, 180, 160)).save(path)
        rows.append({'id': str(i), 'image_path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'label': str(i%2), 'group': str(i//4), 'partition': 'train' if i<4 else 'validation'})
    return tmp_path, rows


def test_exact_cache_and_workers(fixture):
    path, rows = fixture
    build_cache(rows, path, path/'cache', 96, 'manifest')
    cache = ImageCache(path/'cache', rows, 96, 'manifest')
    classes = {'0': 0, '1': 1}
    baseline = GlyphDataset(rows, path, classes, 96, 'rgb')
    cached = cache.dataset(rows, classes)
    for i in range(len(rows)):
        assert torch.equal(cached[i][0], baseline[i][0])
        assert cached[i][1] == baseline[i][1]
    for worker_count in (0, 2):
        loader = make_loader(cached, LoaderSettings(worker_count, 2, 3), 'cpu')
        assert torch.equal(torch.cat([x for x, y in loader]), torch.stack([baseline[i][0] for i in range(len(rows))]))
        del loader


def test_all_pixel_values():
    tensor = torch.from_numpy(np.arange(256, dtype=np.float32) / 255)
    assert torch.equal(restore_pixels(encode_pixels(tensor)), tensor)
    with pytest.raises(ValueError, match='roundtrip'):
        encode_pixels(torch.tensor([.12345]))


def test_reserved_and_corrupt(fixture):
    path, rows = fixture
    with pytest.raises(ValueError, match='development'):
        build_cache([dict(rows[0], partition='test')], path, path/'bad', 96, 'manifest')
    with pytest.raises(ValueError, match='checksum'):
        build_cache([dict(rows[0], sha256='0'*64)], path, path/'bad', 96, 'manifest')
    assert not (path/'bad').exists()
    build_cache(rows, path, path/'cache', 96, 'manifest')
    with pytest.raises(ValueError, match='provenance'):
        ImageCache(path/'cache', rows[::-1], 96, 'manifest')
    with (path/'cache/pixels.npy').open('ab') as stream:
        stream.write(b'bad')
    with pytest.raises(ValueError, match='bytes'):
        ImageCache(path/'cache', rows, 96, 'manifest')


@pytest.mark.parametrize('epoch', [1, 2, 10])
def test_original_order(epoch):
    rows = list(range(101))
    expected = torch.cat(list(DataLoader(rows, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(17+epoch-1)))).tolist()
    sampler = EpochSampler(len(rows), 17)
    sampler.epoch = epoch
    assert list(sampler) == expected


def test_persistent_order():
    rows = list(range(101))
    sampler = EpochSampler(len(rows), 17)
    loader = make_loader(rows, LoaderSettings(2, 2, 32), 'cpu', sampler)
    for epoch in (1, 2):
        sampler.epoch = epoch
        expected = torch.cat(list(DataLoader(rows, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(17+epoch-1)))).tolist()
        assert torch.cat(list(loader)).tolist() == expected
    del loader


@pytest.mark.parametrize('mode', ['cnn', 'weighted', 'hybrid'])
def test_resume_equivalence(fixture, mode):
    path, rows = fixture
    build_cache(rows, path, path/'cache', 96, 'manifest')
    cache = ImageCache(path/'cache', rows, 96, 'manifest')
    task = {'fold': 1, 'model': mode}
    config = {'seed': 17, 'epochs': 2, 'threads': 1, 'hybrid_config': {'architecture': 'hybrid', 'size': 96, 'width': 32, 'depth': 1, 'heads': 4, 'embedding': 128}, 'loader': vars(LoaderSettings(0, 2, 32))}
    baseline = train_task(rows[:4], rows[4:], cache, task, config, path/'full', 'cpu')
    assert train_task(rows[:4], rows[4:], cache, task, config, path/'resume', 'cpu', stop_after=1) is None
    with pytest.raises(ValueError, match='Explicit resume'):
        train_task(rows[:4], rows[4:], cache, task, config, path/'resume', 'cpu')
    with pytest.raises(ValueError, match='differs'):
        train_task(rows[:4], rows[4:], cache, task, dict(config, threads=2), path/'resume', 'cpu', resume=True)
    assert train_task(rows[:4], rows[4:], cache, task, config, path/'resume', 'cpu', resume=True) == baseline
    a = torch.load(path/'full/final.pt', weights_only=True)['model']
    b = torch.load(path/'resume/final.pt', weights_only=True)['model']
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert train_task(rows[:4], rows[4:], cache, task, config, path/'resume', 'cpu', resume=True) == baseline


def test_allocator():
    devices = [{'index': 0, 'uuid': 'GPU-a'}, {'index': 1, 'uuid': 'GPU-b'}]
    assert select_devices(['1', 'GPU-a'], devices) == devices[::-1]
    with pytest.raises(ValueError):
        select_devices(['0', 'GPU-a'], devices)
    assert allocate(list(range(5)), devices) == [[0, 2, 4], [1, 3]]


def test_legacy_lock_exclusion(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    root, repo = tmp_path/'research', tmp_path/'repo'
    root.mkdir(); repo.mkdir()
    devices = [{'uuid': 'GPU-a'}, {'uuid': 'GPU-b'}]
    with exclusive_session(root, repo, devices) as descriptors:
        assert len(descriptors) >= 5
        with pytest.raises(ResourceBusy):
            with exclusive_session(root, repo, devices):
                pass
    with exclusive_session(root, repo, devices):
        pass


@pytest.mark.parametrize('mode', ['cnn', 'weighted', 'hybrid'])
def test_reference_protocol_equivalence(fixture, mode):
    from pictoglyphml.evaluation.extension.folds import train_fold
    path, rows = fixture
    build_cache(rows, path, path/'cache', 96, 'manifest')
    cache = ImageCache(path/'cache', rows, 96, 'manifest')
    hybrid = {'architecture': 'hybrid', 'size': 96, 'width': 32, 'depth': 1, 'heads': 4, 'embedding': 128}
    config = {'seed': 17, 'epochs': 2, 'threads': 1, 'hybrid_config': hybrid, 'loader': vars(LoaderSettings(0, 2, 32))}
    a = train_fold(rows[:4], rows[4:], path, mode, 2, 'cpu', 1, path/'original', hybrid_config=hybrid)
    b = train_task(rows[:4], rows[4:], cache, {'fold': 1, 'model': mode}, config, path/'cached', 'cpu')
    assert a == b
    x = torch.load(path/'original/final.pt', weights_only=True)['model']
    y = torch.load(path/'cached/final.pt', weights_only=True)['model']
    assert all(torch.equal(x[k], y[k]) for k in x)
