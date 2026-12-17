"""Export a traceable description of the frozen visual checkpoint without loading weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

MODEL = 'google/siglip2-base-patch16-naflex'
REVISION = 'b53b807d3a2d5e2b3911292f2d69e5341cdc064c'


def describe(config_path: Path, *, pinned_cache: bool = False) -> dict:
    raw = config_path.read_bytes()
    config = json.loads(raw)
    if config.get('model_type') != 'siglip2':
        raise ValueError('Expected a SigLIP2 model configuration')
    vision = config['vision_config']
    fields = ('hidden_size', 'intermediate_size', 'num_hidden_layers', 'num_attention_heads', 'patch_size', 'num_channels')
    values = {key: vision[key] for key in fields}
    if any(type(value) is not int or value < 1 for value in values.values()):
        raise ValueError('Vision dimensions must be positive integers')
    hidden, heads = values['hidden_size'], values['num_attention_heads']
    if hidden % heads:
        raise ValueError('Hidden size is not divisible by attention heads')
    if (hidden, values['intermediate_size'], values['num_hidden_layers'], heads, values['patch_size'], values['num_channels']) != (768, 3072, 12, 12, 16, 3):
        raise ValueError('Configuration differs from the pinned base vision profile; inspect before drawing')
    if vision.get('vision_use_head', True) is False:
        raise ValueError('Configuration disables the expected vision pooling head')
    if vision.get('hidden_act') not in ('gelu_pytorch_tanh', 'gelu', 'gelu_new', 'gelu_fast'):
        raise ValueError('Unexpected or missing activation')
    return {'model': MODEL, 'expected_revision': REVISION, 'configuration_origin': 'PINNED_LOCAL_HUB_CACHE' if pinned_cache else 'OPERATOR_SUPPLIED_NOT_REVISION_VERIFIED', 'config_sha256': hashlib.sha256(raw).hexdigest(), 'vision': {**values, 'attention_head_dimension': hidden // heads, 'flattened_rgb_patch': values['patch_size'] ** 2 * values['num_channels'], 'activation': vision['hidden_act'], 'position_patch_count': vision.get('num_patches')}, 'encoder_mlp': [hidden, values['intermediate_size'], hidden], 'output_dimension': hidden, 'project_training': 'FROZEN_PRETRAINED_ENCODER', 'sequence_model': 'NOT_PART_OF_THIS_VISUAL_ENCODER', 'scope': 'Configuration-derived architecture; does not inspect tensor weights or prove runtime model identity.'}


def cached_config() -> Path:
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(MODEL, 'config.json', revision=REVISION)
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise FileNotFoundError('Pinned configuration is not in the local Hugging Face cache; provide --config for an explicitly unverified local copy')
    return Path(cached)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Explicit local config; revision is not verified')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = describe(args.config if args.config else cached_config(), pinned_cache=args.config is None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
