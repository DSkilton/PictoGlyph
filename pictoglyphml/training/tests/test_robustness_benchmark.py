from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from pictoglyphml.evaluation.robustness_benchmark import CheckpointAdapter, aggregate_details, damage, evaluate_model, select_rows, frequency_band
from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.integrity import digest
from pictoglyphml.models.visual import GlyphCNN
from pictoglyphml.models.specialist import ModelConfig, SpecialistModel


def test_sampling_and_masks():
    rows = [{'id': str(i), 'label': str(i % 2), 'partition': 'validation' if i < 10 else 'test'} for i in range(12)]
    a = select_rows(rows, 2, 17)
    b = select_rows(list(reversed(rows)), 2, 17)
    assert len(a) == 4 and {r['id'] for r in a} == {r['id'] for r in b}
    assert all(r['partition'] == 'validation' for r in a)
    images = torch.zeros(3, 3, 32, 32)
    full = damage(images, ['x', 'y', 'z'], .25, 17)
    assert torch.equal(full[1:2], damage(images[1:2], ['y'], .25, 17))
    assert full.sum().item() == 3 * 3 * 16 * 16
    assert torch.equal(damage(images, ['x', 'y', 'z'], 0, 17), images)
    assert images.sum() == 0
    assert frequency_band(99) == '0-99' and frequency_band(100) == '100-999'


@pytest.mark.parametrize('trainer', ['visual', 'specialist', 'hybrid'])
def test_checkpoint_and_evaluation(tmp_path, trainer):
    torch.set_num_threads(2)
    root = tmp_path/'research'
    image_root = root/'images'
    image_root.mkdir(parents=True)
    folder = root/'checkpoints'/'example'
    folder.mkdir(parents=True)
    config = QueueConfiguration(root, Path(__file__).resolve().parents[3])
    classes = {'a': 0, 'b': 1}
    settings = {'size': 32, 'variant': 'rgb', 'classes': classes, 'embedding_dim': 8}
    state = {'epoch': 1}
    if trainer == 'visual':
        model = GlyphCNN(2, 8)
    else:
        from dataclasses import asdict
        cfg = ModelConfig(2, architecture='hybrid' if trainer == 'hybrid' else 'cnn', size=32, width=32, depth=1, heads=2, embedding=8)
        model = SpecialistModel(cfg)
        settings['model'] = asdict(cfg)
        state.update(config=asdict(cfg), classes=classes, release_sha256='fixture')
    state['model'] = model.state_dict()
    torch.save(state, folder/'best.pt')
    rows = []
    for i, partition in enumerate(['train', 'train', 'validation', 'validation', 'test']):
        path = image_root/f'{i}.png'
        if partition == 'validation':
            Image.new('RGB', (32, 32), (i*20, 20, 20)).save(path)
        rows.append({'id': str(i), 'label': 'ab'[i%2], 'group': partition, 'partition': partition, 'image_path': path.name, 'sha256': digest(path) if path.exists() else 'unused'})
    path = folder/'vectors.npz'
    np.savez(path, ids=np.array(['0','1','2','3']), vectors=np.arange(1,33,dtype=np.float32).reshape(4,8))
    run = {'settings': settings, 'folder': folder, 'vector_path': path, 'vector_key': 'vectors', 'summary': {'job_id': 'example', 'checkpoint_sha256': digest(folder/'best.pt'), 'vectors_sha256': digest(path), 'release_sha256': 'fixture', 'best_epoch': 1}}
    source = {}
    for name in ['configuration/learning.py', 'training/visual_research/data.py', 'models/visual.py', 'models/specialist.py']:
        relative = f'pictoglyphml/{name}'
        source[relative] = digest(config.repository/relative)
    job = {'id': 'example', 'trainer': 'specialist' if trainer == 'hybrid' else trainer, 'approval': {'image_root': str(image_root), 'code_sha256': source}}
    adapter = CheckpointAdapter(config, job, run, rows)
    chosen = select_rows(rows, 0, 17)
    metrics, details = evaluate_model(adapter, run, rows, chosen, [0., .25], 2, 17)
    assert len(metrics) == 2 and len(details) == 4
    assert all(r['id'] in {'2','3'} for r in details)
    assert all(r['test_evaluated'] is False and r['parameters'] > 0 for r in metrics)
    assert len(aggregate_details(details, 'label')) == 4
    with pytest.raises(ValueError, match='Only validation'):
        adapter.load_images([rows[-1]])
    source['pictoglyphml/models/visual.py'] = 'bad'
    with pytest.raises(ValueError, match='source changed'):
        CheckpointAdapter(config, job, run, rows)
