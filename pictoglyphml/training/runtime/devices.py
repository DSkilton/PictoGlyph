from __future__ import annotations

import re
import subprocess
from contextlib import contextmanager, ExitStack
from pathlib import Path

from pictoglyphml.training.queue.configuration import QueueConfiguration
from pictoglyphml.training.queue.resource_manager import GPUResourceManager


def discover():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    devices = []
    for line in result.stdout.splitlines():
        index, uuid, name, memory = [part.strip() for part in line.split(',', 3)]
        if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', uuid):
            raise ValueError('Unexpected GPU UUID')
        devices.append({'index': int(index), 'uuid': uuid, 'name': name, 'memory_mib': int(memory)})
    return devices


def select_devices(requested, available):
    selected = []
    for identifier in requested:
        match = [d for d in available if identifier in (str(d['index']), d['uuid'])]
        if len(match) != 1 or match[0] in selected:
            raise ValueError(f'Unknown or repeated GPU: {identifier}')
        selected.append(match[0])
    if not selected:
        raise ValueError('No GPUs selected')
    return selected


def allocate(tasks, devices):
    if not devices:
        raise ValueError('No devices')
    return [tasks[i::len(devices)] for i in range(len(devices))]


@contextmanager
def exclusive_session(root, live_repository, devices, legacy_aliases=()):
    root, live_repository = Path(root).resolve(strict=True), Path(live_repository).resolve(strict=True)
    additional = [root / 'training-queue/extended-runner.lock', root / 'training-queue/overnight-coordinator.lock']
    additional.extend(Path(path) for path in legacy_aliases if Path(path).is_file())
    config = QueueConfiguration(root=root, repository=live_repository, additional_locks=tuple(additional))
    per_device = tuple(Path.home() / '.local/state/pictoglyph' / f'{d["uuid"]}.lock' for d in devices)
    class DeviceLocks:
        gpu_locks = per_device
    with ExitStack() as stack:
        shared = stack.enter_context(GPUResourceManager(config).acquire())
        individual = stack.enter_context(GPUResourceManager(DeviceLocks()).acquire())
        yield shared + individual
