from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


class TrainingPaused(Exception):
    pass


def identity(args, out):
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in ('resume', 'pause_file', 'gpu_lock', 'device')}
    settings['device_type'] = torch.device(args.device).type
    config = json.loads((out / 'configuration.json').read_text())
    settings['code'] = config['code_sha256']
    settings['torch'] = str(torch.__version__)
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class EpochCheckpoint:
    def __init__(self, args, output):
        self.args = args
        self.output = output
        self.signature = identity(args, output)

    def load(self, phase):
        path = self.output / (phase + '-latest.pt')
        if not self.args.resume or not path.is_file():
            return None
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['signature'] != self.signature or state['phase'] != phase:
            raise ValueError('Checkpoint configuration or code changed.')
        return state

    def restore_rng(self, state):
        torch.set_rng_state(state['cpu_rng'])
        if self.args.device.startswith('cuda'):
            torch.cuda.set_rng_state(state['cuda_rng'], device=self.args.device)

    def save(self, phase, state):
        path = self.output / (phase + '-latest.pt')
        temp = path.with_suffix('.tmp')
        state = {**state, 'signature': self.signature, 'phase': phase, 'cpu_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state(self.args.device) if self.args.device.startswith('cuda') else None}
        torch.save(state, temp)
        temp.replace(path)
        if self.args.pause_file is not None and self.args.pause_file.exists():
            raise TrainingPaused(f'Paused at {phase} epoch {len(state["history"])}; checkpoint saved.')
