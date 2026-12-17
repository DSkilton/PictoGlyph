from __future__ import annotations

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def atomic_save(value, path):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def save_epoch(path, identity, epoch, model, optimizer, history, device):
    value = {'schema': 1, 'identity': identity, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history, 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device) if device.startswith('cuda') else None}
    atomic_save(value, path)


def restore_epoch(path, identity, model, optimizer, device):
    value = torch.load(path, map_location='cpu', weights_only=False)
    if value.get('schema') != 1 or value.get('identity') != identity:
        raise ValueError('Checkpoint protocol, source, data or hardware differs')
    if value['epoch'] < 1 or [r['epoch'] for r in value['history']] != list(range(1, value['epoch'] + 1)):
        raise ValueError('Invalid checkpoint history')
    model.load_state_dict(value['model'])
    optimizer.load_state_dict(value['optimizer'])
    random.setstate(value['python_rng'])
    np.random.set_state(value['numpy_rng'])
    torch.set_rng_state(value['torch_rng'])
    if device.startswith('cuda'):
        torch.cuda.set_rng_state(value['cuda_rng'], device=device)
    return value['epoch'], value['history']
