from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Sampler


@dataclass(frozen=True)
class LoaderSettings:
    workers: int = 2
    prefetch: int = 2
    batch_size: int = 32

    def __post_init__(self):
        if self.workers < 0 or self.prefetch < 1 or self.batch_size < 1:
            raise ValueError('Invalid loader settings')


class EpochSampler(Sampler):
    def __init__(self, length, seed):
        self.length, self.seed, self.epoch = length, seed, 1

    def __len__(self):
        return self.length

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch - 1)
        torch.empty((), dtype=torch.int64).random_(generator=generator)
        return iter(torch.randperm(self.length, generator=generator).tolist())


def make_loader(dataset, settings, device, sampler=None):
    options = {'num_workers': settings.workers, 'pin_memory': device.startswith('cuda'), 'generator': torch.Generator().manual_seed(17)}
    if settings.workers:
        options.update(persistent_workers=True, prefetch_factor=settings.prefetch, multiprocessing_context='spawn')
    return DataLoader(dataset, batch_size=settings.batch_size, sampler=sampler, **options)
