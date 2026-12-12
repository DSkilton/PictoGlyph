from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import io
import json
import os
import threading
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Header, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'
DIMENSION = 768
MAX_BYTES = 20_000_000
MAX_PIXELS = 4_000_000
TOKEN_HEADER = 'X-PictoGlyph-Import-Token'


class CropRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    cropSha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    pngBase64: str = Field(min_length=1, max_length=((MAX_BYTES + 2)//3)*4)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def profile_for(configuration):
    canonical = json.dumps(configuration, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    digest = sha(canonical.encode('utf-8'))
    return {'profileKey': 'siglip2-rgb-' + digest, 'modelName': MODEL, 'modelRevision': REVISION, 'representation': 'RAW_VISUAL', 'dimension': DIMENSION, 'configurationJson': canonical, 'configurationSha256': digest}


@lru_cache(maxsize=1)
def configured_profile():
    from pictoglyphml.experiments import pg_image_augmentation as augmentation
    import torch
    device = os.environ.get('PICTOGLYPH_OBSERVATION_DEVICE', 'cpu')
    if device not in ('cpu', 'cuda'):
        raise ValueError('Device must be cpu or cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return profile_for({'model': MODEL, 'revision': REVISION, 'representation': 'RAW_VISUAL', 'dimension': DIMENSION,
                        'input': 'RGB', 'layout': 'CHW', 'normalization': 'l2', 'device': device,
                        'dtype': 'float16' if device == 'cuda' else 'float32',
                        'hardware': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
                        'encoderSha256': sha(Path(augmentation.__file__).read_bytes()),
                        'runtime': {name: version(name) for name in ('torch', 'transformers', 'numpy', 'pillow')}})


@lru_cache(maxsize=1)
def configured_encoder():
    from pictoglyphml.experiments.pg_image_augmentation import FrozenImageEncoder
    device = json.loads(configured_profile()['configurationJson'])['device']
    return FrozenImageEncoder({'model': MODEL, 'revision': REVISION}, device)


def decode_crop(request):
    try:
        data = base64.b64decode(request.pngBase64, validate=True)
        if not 0 < len(data) <= MAX_BYTES or sha(data) != request.cropSha256:
            raise ValueError('Crop checksum or size mismatch')
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'PNG' or image.width * image.height > MAX_PIXELS or getattr(image, 'n_frames', 1) != 1 or image.getexif().get(274, 1) != 1:
                raise ValueError('Expected a bounded, single-frame PNG')
            return image.convert('RGB')
    except (ValueError, binascii.Error, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, 'Invalid PNG crop or checksum') from error


def build_router(profile_provider=configured_profile, encoder_provider=configured_encoder, token_provider=lambda: os.environ.get('PICTOGLYPH_RESEARCH_IMPORT_TOKEN', '')):
    router = APIRouter(prefix='/observations/embedding', tags=['observation-embedding'])
    lock = threading.Lock()

    def authorize(supplied):
        token = token_provider()
        if not token or not supplied or not hmac.compare_digest(token.encode(), supplied.encode()):
            raise HTTPException(401, 'Missing or invalid import token')

    @router.get('/profile')
    def profile(token: str | None = Header(default=None, alias=TOKEN_HEADER)):
        authorize(token)
        return profile_provider()

    @router.post('')
    def embed(request: CropRequest, token: str | None = Header(default=None, alias=TOKEN_HEADER)):
        authorize(token)
        crop = decode_crop(request)
        with lock:
            result = np.asarray(encoder_provider()([crop]), dtype=np.float64)
        if result.shape != (1, DIMENSION) or not np.isfinite(result).all() or abs(np.linalg.norm(result[0])-1) > 1e-3:
            raise HTTPException(502, 'Encoder returned an invalid normalized vector')
        return {'profile': profile_provider(), 'cropSha256': request.cropSha256, 'vector': result[0].tolist()}

    return router


router = build_router()
