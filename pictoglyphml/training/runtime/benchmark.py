import random
import time

from pictoglyphml.evaluation.extension import core, folds
from pictoglyphml.training.visual_research.data import GlyphDataset
from pictoglyphml.training.runtime.cache import ImageCache
from pictoglyphml.training.runtime.loading import LoaderSettings, make_loader


def benchmark(root, cache_path, sample_count, workers):
    path, rows = core.manifest(root)
    sample = random.Random(core.SEED).sample(rows, min(sample_count, len(rows)))
    classes = {v: i for i, v in enumerate(sorted({r['label'] for r in sample}))}
    cache = ImageCache(cache_path, rows, folds.SIZE, core.digest(path))
    datasets = {'original': GlyphDataset(sample, root / 'releases/hiragana-v1-candidate', classes, folds.SIZE, 'rgb'), 'cached': cache.dataset(sample, classes)}
    results = []
    for name, dataset in datasets.items():
        for count in workers:
            loader = make_loader(dataset, LoaderSettings(count, 2, folds.BATCH), 'cpu')
            for attempt in (1, 2):
                start = time.perf_counter()
                seen = sum(len(y) for _, y in loader)
                seconds = time.perf_counter() - start
                if seen != len(sample):
                    raise ValueError('Benchmark coverage mismatch')
                results.append({'dataset': name, 'workers': count, 'pass': attempt, 'images': seen, 'seconds': seconds, 'images_per_second': seen / seconds})
            del loader
    return results
