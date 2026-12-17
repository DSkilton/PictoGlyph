"""Runtime identity for exploratory embeddings."""
from pathlib import Path
import hashlib


def frozen_profile(encoder, model, revision, encoder_source):
    import numpy as np
    import torch
    import transformers
    from PIL import Image

    with Path(encoder_source).open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {
        'model': model, 'revision': revision, 'device': str(encoder.device),
        'hardware': torch.cuda.get_device_name(encoder.device) if encoder.device.type == 'cuda' else 'cpu',
        'dtype': str(next(encoder.model.parameters()).dtype), 'torch': str(torch.__version__),
        'transformers': transformers.__version__, 'numpy': np.__version__, 'pillow': Image.__version__,
        'encoder_sha256': checksum,
    }


def shared_source_fingerprints():
    root = Path(__file__).resolve().parents[1]
    names = ('embeddings/profile.py', 'embeddings/validation.py', 'configuration/ingestion.py')
    result = {}
    for name in names:
        with (root / name).open('rb') as stream:
            result[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return result
