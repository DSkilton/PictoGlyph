from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from pictoglyphml.evaluation.extension import folds, core
from pictoglyphml.models import specialist, visual
from pictoglyphml.training.runtime.cache import ImageCache, identity
from pictoglyphml.training.runtime.checkpoint import atomic_save, restore_epoch, save_epoch
from pictoglyphml.training.runtime.devices import allocate, discover, exclusive_session, select_devices
from pictoglyphml.training.runtime.loading import EpochSampler, LoaderSettings, make_loader


def frozen_plan(root, plan_path):
    path, rows = core.manifest(root)
    evidence = json.loads((plan_path / 'plan.json').read_text())
    if evidence['manifest_sha256'] != core.digest(path) or evidence['folds_sha256'] != core.digest(plan_path / 'folds.csv') or evidence['seed'] != core.SEED or evidence['test_evaluated'] is not False:
        raise ValueError('Fold plan provenance mismatch')
    expected, _ = folds.plan(rows, evidence['fold_count'])
    actual = core.read_csv(plan_path / 'folds.csv')
    if len(actual) != len(expected) or expected != {r['group']: int(r['fold']) for r in actual}:
        raise ValueError('Fold assignments changed')
    return path, rows, evidence, expected


def hybrid_settings(root, live_repository, manifest_sha):
    from pictoglyphml.training.context_research.analysis import completed_run, snapshot, SUCCESS
    from pictoglyphml.training.queue.configuration import QueueConfiguration
    config = QueueConfiguration(root=root, repository=live_repository)
    job = next(j for j in snapshot(config) if j['id'] == 'hiragana-hybrid')
    if job['status'] not in SUCCESS:
        raise ValueError('Verified hybrid configuration required')
    item = completed_run(config, job)
    if item['summary']['release_sha256'] != manifest_sha:
        raise ValueError('Hybrid release mismatch')
    return item['settings']['model']


def implementation_identity():
    base = Path(__file__).resolve().parents[2]
    paths = [*Path(__file__).parent.glob('*.py'), *[base / p for p in ('models/visual.py', 'models/specialist.py', 'configuration/learning.py', 'training/visual_research/data.py', 'evaluation/extension/core.py', 'evaluation/extension/folds.py')]]
    return {str(p.relative_to(base)): core.digest(p) for p in sorted(paths)}


def environment_identity(device):
    import sklearn
    result = {'torch': str(torch.__version__), 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'python': platform.python_version(), 'platform': platform.platform(), 'device': device}
    if device.startswith('cuda'):
        result.update(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
    return result


def initialise(seed, threads, device):
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False


def train_task(train, validation, cache, task, config, folder, device, resume=False, stop_after=None):
    if {r['group'] for r in train} & {r['group'] for r in validation} or any(r['partition'] not in core.DEVELOPMENT for r in train + validation):
        raise ValueError('Fold leakage')
    seed, mode, epochs = config['seed'], task['model'], config['epochs']
    initialise(seed, config['threads'], device)
    classes = {v: i for i, v in enumerate(sorted({r['label'] for r in train}))}
    architecture = dict(config['hybrid_config'] or {'architecture': 'hybrid', 'size': folds.SIZE, 'width': 128, 'depth': 2, 'heads': 4, 'embedding': folds.EMBEDDING}, classes=len(classes))
    model = specialist.SpecialistModel(specialist.ModelConfig(**architecture)) if mode == 'hybrid' else visual.GlyphCNN(len(classes), folds.EMBEDDING)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=folds.LEARNING_RATE)
    frequency = Counter(r['label'] for r in train)
    counts = torch.tensor([frequency[label] for label in classes], dtype=torch.float32)
    weights = counts.rsqrt()
    weights = (weights / ((weights * counts).sum() / counts.sum())).to(device)
    sampler = EpochSampler(len(train), seed)
    settings = LoaderSettings(**config['loader'])
    loader = make_loader(cache.dataset(train, classes), settings, device, sampler)
    validation_loader = make_loader(cache.dataset(validation, classes), settings, device)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / 'epoch.pt'
    token = identity({'config': config, 'task': task, 'environment': environment_identity(device), 'train': [r['id'] for r in train], 'validation': [r['id'] for r in validation]})
    result_path = folder / 'result.json'
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if not resume or result['identity'] != token or result['checkpoint_sha256'] != core.digest(folder / 'final.pt') or result['predictions_sha256'] != core.digest(folder / 'predictions.csv') or result['history_sha256'] != core.digest(folder / 'history.csv'):
            raise ValueError('Completed task evidence mismatch')
        return result['metrics']
    history, completed = [], 0
    if checkpoint.exists():
        if not resume:
            raise ValueError('Explicit resume required')
        completed, history = restore_epoch(checkpoint, token, model, optimizer, device)
        if completed > epochs:
            raise ValueError('Checkpoint exceeds scheduled epochs')
    elif any(folder.iterdir()):
        raise ValueError('Unexpected partial task directory without checkpoint')
    for epoch in range(completed + 1, epochs + 1):
        sampler.epoch = epoch
        model.train()
        started = time.perf_counter()
        loss_sum, seen, loader_wait = 0., 0, 0.
        last = time.perf_counter()
        for x, y in loader:
            loader_wait += time.perf_counter() - last
            x, y = x.to(device, non_blocking=device.startswith('cuda')), y.to(device, non_blocking=device.startswith('cuda'))
            optimizer.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model(x)[0], y, reduction='none')
            loss = (ce * weights[y]).mean() if mode == 'weighted' else ce.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
            seen += len(y)
            last = time.perf_counter()
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if seen != len(train):
            raise ValueError('Training coverage mismatch')
        history.append({'epoch': epoch, 'training_loss': loss_sum / seen, 'seconds': elapsed, 'images_per_second': seen / elapsed, 'loader_wait_seconds': loader_wait})
        save_epoch(checkpoint, token, epoch, model, optimizer, history, device)
        print(f'{folder.name}: epoch {epoch}/{epochs}, loss {loss_sum / seen:.6f}, {seen / elapsed:.1f} images/s', flush=True)
        if stop_after is not None and epoch >= stop_after:
            return None
    model.eval()
    inverse = {i: v for v, i in classes.items()}
    predictions = []
    with torch.inference_mode():
        for x, _ in validation_loader:
            predictions.extend(inverse[v] for v in model(x.to(device, non_blocking=device.startswith('cuda')))[0].argmax(1).cpu().tolist())
    if len(predictions) != len(validation):
        raise ValueError('Validation coverage mismatch')
    details = [{'id': r['id'], 'label': r['label'], 'group': r['group'], 'predicted_label': p, 'supported': r['label'] in classes, 'correct': p == r['label']} for r, p in zip(validation, predictions)]
    observed = sorted({r['label'] for r in validation})
    correct = Counter(r['label'] for r in details if r['correct'])
    support = Counter(r['label'] for r in validation)
    metrics = {'accuracy': sum(r['correct'] for r in details) / len(details), 'balanced_accuracy': float(np.mean([correct[l] / support[l] for l in observed])), 'macro_f1': float(f1_score([r['label'] for r in details], predictions, labels=observed, average='macro', zero_division=0)), 'queries': len(details), 'unsupported': sum(not r['supported'] for r in details)}
    atomic_save({'model': model.state_dict(), 'classes': classes, 'mode': mode, 'epochs': epochs, 'size': folds.SIZE, 'embedding': architecture['embedding'] if mode == 'hybrid' else folds.EMBEDDING, 'model_config': architecture if mode == 'hybrid' else None}, folder / 'final.pt')
    for name, records in [('history.csv', history), ('predictions.csv', details)]:
        temporary = folder / (name + '.tmp')
        temporary.unlink(missing_ok=True)
        core.write_csv(temporary, records)
        temporary.replace(folder / name)
    evidence = {'identity': token, 'metrics': metrics, 'checkpoint_sha256': core.digest(folder / 'final.pt'), 'history_sha256': core.digest(folder / 'history.csv'), 'predictions_sha256': core.digest(folder / 'predictions.csv'), 'test_evaluated': False}
    temporary = folder / 'result.json.tmp'
    temporary.unlink(missing_ok=True)
    core.write_json(temporary, evidence)
    temporary.replace(result_path)
    return metrics


def worker(output, slot, resume):
    config = json.loads((output / 'configuration.json').read_text())
    root = Path(config['root'])
    path, rows, evidence, assignments = frozen_plan(root, Path(config['plan']))
    cache = ImageCache(config['cache'], rows, folds.SIZE, core.digest(path))
    if config['source'] != implementation_identity() or config['manifest_sha256'] != core.digest(path) or config['plan_sha256'] != evidence['folds_sha256'] or config['cache_identity'] != identity(cache.metadata):
        raise ValueError('Run provenance mismatch')
    device = 'cpu' if config['devices'][slot]['uuid'] == 'cpu' else 'cuda:0'
    if device != 'cpu':
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or os.environ.get('CUDA_VISIBLE_DEVICES') != config['devices'][slot]['uuid']:
            raise ValueError('GPU isolation mismatch')
    for task in config['assignments'][slot]:
        fold = task['fold']
        train = [r for r in rows if assignments[r['group']] != fold]
        val = [r for r in rows if assignments[r['group']] == fold]
        result = train_task(train, val, cache, task, config, output / f'fold-{fold}-{task["model"]}', device, resume)
        print({'fold': fold, 'model': task['model'], **result}, flush=True)


def aggregate(output, config):
    results = []
    for tasks in config['assignments']:
        for task in tasks:
            folder = output / f'fold-{task["fold"]}-{task["model"]}'
            result = json.loads((folder / 'result.json').read_text())
            results.append({**task, **result['metrics']})
    results.sort(key=lambda r: (r['fold'], config['models'].index(r['model'])))
    summaries = []
    for model in config['models']:
        subset = [r for r in results if r['model'] == model]
        for metric in ('accuracy', 'balanced_accuracy', 'macro_f1'):
            values = [r[metric] for r in subset]
            summaries.append({'model': model, 'metric': metric, 'mean': float(np.mean(values)), 'sample_std': float(np.std(values, ddof=1)), 'worst': min(values)})
    for name, rows in [('fold-results.csv', results), ('summary.csv', summaries)]:
        temporary = output / (name + '.tmp')
        temporary.unlink(missing_ok=True)
        core.write_csv(temporary, rows)
        temporary.replace(output / name)


def run(args):
    from contextlib import nullcontext
    from pictoglyphml.training.runtime.devices import exclusive_session
    root, plan_path, output = args.root.resolve(strict=True), args.plan.resolve(strict=True), args.output.resolve()
    live = args.live_repository.resolve(strict=True)
    path, rows, evidence, _ = frozen_plan(root, plan_path)
    cache = ImageCache(args.cache, rows, folds.SIZE, core.digest(path))
    devices = [{'uuid': 'cpu', 'name': 'CPU'}] if args.devices == ['cpu'] else select_devices(args.devices, discover())
    tasks = [{'fold': fold, 'model': model} for fold in range(1, evidence['fold_count'] + 1) for model in args.models]
    hybrid = hybrid_settings(root, live, core.digest(path)) if 'hybrid' in args.models else None
    if hybrid and hybrid['size'] != folds.SIZE:
        raise ValueError('Hybrid input size differs from cache')
    config = {'schema': 1, 'root': str(root), 'plan': str(plan_path), 'cache': str(cache.path), 'manifest_sha256': core.digest(path), 'plan_sha256': evidence['folds_sha256'], 'cache_identity': identity(cache.metadata), 'seed': core.SEED, 'epochs': args.epochs, 'threads': args.threads, 'models': args.models, 'hybrid_config': hybrid, 'loader': vars(LoaderSettings(args.workers, args.prefetch, folds.BATCH)), 'devices': devices, 'assignments': allocate(tasks, devices), 'source': implementation_identity(), 'test_evaluated': False, 'protocol': 'Fresh fixed-epoch grouped cross-validation, cached exact preprocessing, same batch size and seeded sample order; independent tasks, no reserved test.'}
    lock = nullcontext(()) if args.devices == ['cpu'] else exclusive_session(root, live, devices, legacy_aliases=(Path('/mnt/i/PictoGlyph/research/experiments/eligible-embeddings.lock'),))
    with lock as descriptors:
        if args.resume:
            if json.loads((output / 'configuration.json').read_text()) != config:
                raise ValueError('Resume configuration differs')
        else:
            core.output_directory(output)
            core.write_json(output / 'configuration.json', config)
        import fcntl
        with (output / 'session.lock').open('a') as session:
            fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
            children = []
            try:
                for slot, device in enumerate(devices):
                    if not config['assignments'][slot]:
                        continue
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if device['uuid'] == 'cpu' else device['uuid'], OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
                    command = [sys.executable, '-B', '-u', '-m', 'pictoglyphml.training.runtime', '_worker', '--output', str(output), '--slot', str(slot), '--lock-fds', ','.join(map(str, (*descriptors, session.fileno())))]
                    if args.resume:
                        command.append('--resume')
                    children.append(subprocess.Popen(command, env=env, pass_fds=(*descriptors, session.fileno())))
                while children:
                    failed = [child for child in children if child.poll() not in (None, 0)]
                    if failed:
                        raise RuntimeError(f'Worker failed with exit code {failed[0].returncode}; resume from last completed epoch')
                    if all(child.poll() == 0 for child in children):
                        break
                    time.sleep(1)
            finally:
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                for child in children:
                    child.wait()
            aggregate(output, config)
