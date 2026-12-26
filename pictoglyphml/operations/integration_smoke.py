"""Bounded integration checks using synthetic images; no research records are read or written."""
import argparse
import json
import os
from pathlib import Path


def model_smoke(device):
    import torch
    from pictoglyphml.models.visual import GlyphCNN
    from pictoglyphml.models.specialist import ModelConfig, SpecialistModel
    from pictoglyphml.embeddings.validation import valid_unit_vectors

    torch.manual_seed(17)
    images = torch.rand(4, 3, 96, 96, device=device)
    labels = torch.tensor([0, 1, 2, 3], device=device)
    results = {}
    for name, model in [('cnn', GlyphCNN(4)), ('hybrid', SpecialistModel(ModelConfig(classes=4, architecture='hybrid', size=96, width=32, depth=1, heads=4, embedding=128)))]:
        model = model.to(device).train()
        optimiser = torch.optim.AdamW(model.parameters(), lr=0.001)
        optimiser.zero_grad()
        logits, embedding, *_ = model(images)
        if logits.shape != (4, 4) or not valid_unit_vectors(embedding.detach().cpu().numpy(), 4, 128):
            raise RuntimeError(f'{name}: unexpected logits or vector contract')
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f'{name}: non-finite loss')
        loss.backward()
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None) or not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.parameters()):
            raise RuntimeError(f'{name}: invalid gradients')
        optimiser.step()
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise RuntimeError(f'{name}: non-finite updated parameters')
        results[name] = {'logits_shape': list(logits.shape), 'embedding_shape': list(embedding.shape), 'loss': float(loss.detach().cpu())}
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return results


def service_smoke():
    from fastapi.testclient import TestClient
    from app.observation_main import app
    with TestClient(app) as client:
        response = client.get('/health')
        if response.status_code != 200 or response.json() != {'status': 'ok'}:
            raise RuntimeError('FastAPI health contract failed')
        paths = client.get('/openapi.json').json()['paths']
        expected = {'/health', '/v1/process', '/observations/embedding/profile', '/observations/embedding'}
        if not expected.issubset(paths):
            raise RuntimeError(f'Missing service routes: {sorted(expected - set(paths))}')
        if client.get('/observations/embedding/profile').status_code != 401:
            raise RuntimeError('Observation profile did not reject unauthenticated request')
    return {'health': 'ok', 'required_routes': sorted(expected), 'unauthenticated_profile': 401}


def frozen_encoder_smoke():
    from PIL import Image, ImageDraw
    from pictoglyphml.experiments import image_augmentation
    from pictoglyphml.embeddings.profile import frozen_profile
    from pictoglyphml.embeddings.validation import valid_unit_vectors
    import numpy as np

    model = 'google/siglip2-base-patch16-naflex'
    revision = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise RuntimeError('Frozen encoder smoke requires offline mode')
    image = Image.new('RGB', (96, 96), 'white')
    ImageDraw.Draw(image).line((12, 12, 84, 84), fill='black', width=5)
    other = Image.new('RGB', (96, 96), 'white')
    ImageDraw.Draw(other).ellipse((12, 12, 84, 84), outline='black', width=5)
    encoder = image_augmentation.FrozenImageEncoder({'model': model, 'revision': revision}, 'cuda:0')
    vectors = encoder([image, other])
    if not valid_unit_vectors(vectors, 2, 768):
        raise RuntimeError('Frozen encoder failed the 768-dimensional vector contract')
    profile = frozen_profile(encoder, model, revision, image_augmentation.__file__)
    return {'shape': list(vectors.shape), 'norms': np.linalg.norm(vectors, axis=1).tolist(), 'profile': profile}


def gpu_smoke(live_repository, live_research):
    from pictoglyphml.training.queue import QueueConfiguration, GPUResourceManager
    configuration = QueueConfiguration(live_research, live_repository)
    if not live_research.is_dir() or not live_repository.is_dir():
        raise RuntimeError('Live paths must exist for shared GPU lock coordination')
    with GPUResourceManager(configuration).acquire():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        report = {'device': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'models': model_smoke('cuda:0')}
        torch.cuda.empty_cache()
        report['frozen_encoder'] = frozen_encoder_smoke()
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--live-repository', type=Path)
    parser.add_argument('--live-research', type=Path)
    args = parser.parse_args()
    if args.device == 'cuda':
        if args.live_repository is None or args.live_research is None:
            parser.error('CUDA requires the original repository and live research path for shared locks')
        result = gpu_smoke(args.live_repository.resolve(strict=True), args.live_research.resolve(strict=True))
    else:
        result = {'models': model_smoke('cpu'), 'service': service_smoke()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
