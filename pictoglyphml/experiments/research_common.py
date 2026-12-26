"""Shared, read-only data and evaluation utilities for PictoGlyph research pilots."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MISSING = {'', 'unknown', 'unc', 'none', 'null', 'n/a'}
METADATA_FIELDS = ('style', 'material', 'region', 'period')


def implementation_fingerprints():
    root = Path(__file__).resolve().parents[1]
    files = sorted(root.rglob('*.py'))
    return {p.name if p.parent == root / 'experiments' else p.relative_to(root).as_posix(): sha(p) for p in files if not any(part in {'tests', '__pycache__', '.ipynb_checkpoints'} for part in p.relative_to(root).parts) and not p.name.startswith('test_')}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def save(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def present(value):
    return str(value or '').strip().lower() not in MISSING


def audit_rows(rows):
    if not rows:
        raise ValueError('No eligible rows')
    for field in ('sha256', 'source_document', 'document_component'):
        partitions = {}
        for row in rows:
            value = row.get(field, '')
            part = row.get('partition', '')
            if part not in ('reference', 'validation', 'test') or not value:
                raise ValueError(f'Missing {field} or invalid partition')
            if partitions.setdefault(value, part) != part:
                raise ValueError(f'Cross-partition {field}: {value}')
    hashes = [r['sha256'] for r in rows]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Repeated eligible image checksums; deduplicate before training')
    if any(len(h) != 64 or any(c not in '0123456789abcdef' for c in h) for h in hashes):
        raise ValueError('Invalid SHA-256')


def mmm_source(cache):
    cache = Path(cache)
    profile = json.loads((cache / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    if key != hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest() or profile['split_sha256'] != sha(cache / 'split.csv'):
        raise ValueError('Cache profile or split hash mismatch')
    rows = [dict(r, script='Egyptian hieroglyphs', symbol_code=r['gardiner_label']) for r in read_csv(cache / 'split.csv') if r['benchmark_status'] == 'ELIGIBLE']
    audit_rows(rows)
    wanted = {r['sha256'] for r in rows if r['partition'] != 'test'}
    with closing(sqlite3.connect((cache / 'embeddings.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        vectors = {h: np.frombuffer(v, dtype='<f4').copy() for h, v in conn.execute('SELECT checksum, vector FROM vectors WHERE profile=? AND variant=?', (key, 'rgb')) if h in wanted}
    return rows, vectors, {'kind': 'MMM', 'profile': key, 'model': profile.get('model'), 'revision': profile.get('revision'), 'split_sha256': profile['split_sha256'], 'metadata_note': 'source-provided style; not independent full historical metadata'}


def external_source(spec):
    spec = Path(spec)
    config = json.loads(spec.read_text())
    manifest = (spec.parent / config['manifest']).resolve()
    archive = (spec.parent / config['vectors']).resolve()
    for path, field in ((manifest, 'manifest_sha256'), (archive, 'vectors_sha256')):
        if sha(path) != config[field]:
            raise ValueError(f'{field} mismatch')
    if not config.get('model') or not config.get('revision') or not config.get('preprocessing'):
        raise ValueError('Model, revision and preprocessing required')
    rows = read_csv(manifest)
    if any(r.get('benchmark_status') != 'ELIGIBLE' for r in rows):
        raise ValueError('External manifest must contain only reviewed eligible rows')
    audit_rows(rows)
    wanted = {r['sha256'] for r in rows if r['partition'] != 'test'}
    with np.load(archive, allow_pickle=False) as data:
        hashes, matrix = data['sha256'], data['vectors']
        if hashes.ndim != 1 or matrix.ndim != 2 or len(hashes) != len(matrix) or len(set(hashes.tolist())) != len(hashes):
            raise ValueError('Invalid embedding archive shape or repeated checksums')
        if set(hashes.tolist()) - wanted:
            raise ValueError('Archive must contain reference/validation vectors only; exclude test vectors')
        vectors = {str(h): v.astype(np.float32) for h, v in zip(hashes, matrix)}
    for row in rows:
        if not row.get('script') or not row.get('symbol_code'):
            raise ValueError('Missing script or symbol_code')
        if row['partition'] != 'test' and row.get('metadata_status') != 'VERIFIED':
            for field in METADATA_FIELDS:
                row[field] = ''
    return rows, vectors, {'kind': 'external', 'spec_sha256': sha(spec), **config, 'metadata_note': 'Only VERIFIED metadata fields retained; caller must independently audit rights and semantics'}


@dataclass
class Dataset:
    x: torch.Tensor
    m: torch.Tensor
    y: torch.Tensor
    n: int
    rows: list
    classes: list
    info: dict
    group_index: torch.Tensor
    group_labels: torch.Tensor

    @property
    def device(self):
        return self.x.device

    @property
    def labels(self):
        return [f"{r['script']}::{r['symbol_code']}" for r in self.rows]

    def subset(self, ids):
        return torch.as_tensor(ids, dtype=torch.long, device=self.device)


def load(args):
    rows, vectors, info = mmm_source(args.cache) if args.cache else external_source(args.dataset)
    rows = sorted((r for r in rows if r['partition'] != 'test'), key=lambda r: (r['partition'] != 'reference', r['sha256']))
    n = sum(r['partition'] == 'reference' for r in rows)
    if not 0 < n < len(rows):
        raise ValueError('Empty reference or validation partition')
    missing = [r['sha256'] for r in rows if r['sha256'] not in vectors]
    if missing:
        raise ValueError(f'Missing {len(missing)} reference/validation embeddings')
    x = np.stack([vectors[r['sha256']] for r in rows])
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Invalid vectors')
    classes = sorted({f"{r['script']}::{r['symbol_code']}" for r in rows[:n]})
    if len(classes) < 2:
        raise ValueError('At least two reference classes required')
    ids = {v: i for i, v in enumerate(classes)}
    y = np.array([ids.get(f"{r['script']}::{r['symbol_code']}", -1) for r in rows], dtype=np.int64)
    metadata, vocabs = [], {}
    for field in METADATA_FIELDS:
        vocab = sorted({r.get(field, '').strip() for r in rows[:n] if present(r.get(field))})
        if not vocab:
            continue
        values = np.asarray([r.get(field, '').strip() for r in rows])
        metadata.append((values[:, None] == np.asarray(vocab)[None, :]).astype(np.float32))
        vocabs[field] = vocab
    m = np.concatenate(metadata, 1) if metadata else np.zeros((len(rows), 1), np.float32)
    device = torch.device(args.device if args.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'cpu')
    info.update(reference=n, validation=len(rows)-n, classes=classes, metadata_vocabulary=vocabs, dimension=x.shape[1], missing_metadata_reference=int((m[:n].sum(1)==0).sum()), missing_metadata_validation=int((m[n:].sum(1)==0).sum()), device=str(device), validation_only=True)
    group_ids = {}
    group_index, group_labels = [], []
    for i,row in enumerate(rows[:n]):
        key = (int(y[i]), row['document_component'])
        if key not in group_ids:
            group_ids[key] = len(group_labels)
            group_labels.append(int(y[i]))
        group_index.append(group_ids[key])
    info['reference_class_document_groups'] = len(group_labels)
    return Dataset(F.normalize(torch.from_numpy(x).float().to(device), dim=1), torch.from_numpy(m).to(device), torch.from_numpy(y).to(device), n, rows, classes, info, torch.tensor(group_index,device=device), torch.tensor(group_labels,device=device))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--cache', type=Path)
    source.add_argument('--dataset', type=Path, help='Verified external manifest/embedding specification JSON')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 42, 73])
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--metadata-dropout', type=float, default=0.15)
    p.add_argument('--no-tensorboard', action='store_true')
    return p


def initialise(args):
    if args.batch_size < 1 or args.lr <= 0 or not 0 <= args.metadata_dropout < 1 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Invalid training settings or repeated seeds')
    data = load(args)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'configuration.json', {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'data': data.info, 'torch': str(torch.__version__), 'numpy': np.__version__, 'implementation_sha256': implementation_fingerprints(), 'determinism': 'seeded; device kernels may differ'})
    print(f'{data.info["reference"]} reference, {data.info["validation"]} validation, {len(data.classes)} classes, device={data.device}', flush=True)
    return data


def features(data, ids, drop=0, use_metadata=True):
    x, m = data.x[ids], data.m[ids]
    if not use_metadata:
        m = torch.zeros_like(m)
    elif drop:
        m = m * (torch.rand((len(ids), 1), device=data.device) >= drop)
    return torch.cat((x, F.normalize(m, dim=1) * 0.5), dim=1)


def balanced_weights(data, ids):
    y = data.y[data.subset(ids)].cpu()
    counts = torch.bincount(y, minlength=len(data.classes)).float()
    return 1 / counts[y]


def sample(data, ids, weights, size, rng):
    indexes = torch.multinomial(weights, size, replacement=True, generator=rng).numpy()
    return data.subset(np.asarray(ids)[indexes])


class DenseEncoder(nn.Module):
    def __init__(self, dim, classes, width=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Dropout(0.15), nn.Linear(width, 128))
        self.head = nn.Linear(128, classes, bias=False)

    def forward(self, x):
        z = F.normalize(self.body(x), dim=1)
        return z, 20 * F.linear(z, F.normalize(self.head.weight, dim=1)), None


def metrics(scores, targets, candidate_ids, labels):
    if not len(targets):
        return None
    if not len(candidate_ids):
        ranks = np.zeros(len(targets), dtype=int)
    else:
        candidate_ids = torch.as_tensor(candidate_ids, dtype=torch.long, device=scores.device)
        ranked = candidate_ids[torch.argsort(scores, dim=1, descending=True, stable=True)]
        match = ranked == targets[:, None]
        ranks = torch.where(match.any(1), match.int().argmax(1)+1, 0).cpu().numpy()
    groups = np.asarray(labels)
    return {'queries': len(ranks), 'unsupported': int((ranks == 0).sum()), **{f'top_{k}': float(((ranks > 0) & (ranks <= k)).mean()) for k in (1,5,10)}, 'mrr': float((1/np.where(ranks>0,ranks,np.inf)).mean()), 'macro_top_1': float(np.mean([(ranks[groups==c]==1).mean() for c in np.unique(groups)]))}


@torch.no_grad()
def encode(model, data, ids, metadata=True):
    model.eval()
    outputs = [model(features(data, batch, use_metadata=metadata)) for batch in data.subset(ids).split(1024)]
    z = torch.cat([o[0] for o in outputs])
    logits = torch.cat([o[1] for o in outputs])
    gates = torch.cat([o[2] for o in outputs]) if outputs[0][2] is not None else None
    return z, logits, gates


@torch.no_grad()
def prototype_eval(model, data, pool=None, metadata=True):
    z, _, gates = encode(model, data, np.arange(len(data.rows)), metadata)
    grouped = torch.zeros((len(data.group_labels), z.shape[1]), device=data.device)
    grouped.index_add_(0, data.group_index, z[:data.n])
    grouped = F.normalize(grouped, dim=1)
    if pool is None:
        sums = torch.zeros((len(data.classes), z.shape[1]), device=data.device)
        sums.index_add_(0, data.group_labels, grouped)
        proto = F.normalize(sums, dim=1)
    else:
        proto = pool(grouped, data.group_labels, len(data.classes))
    ids = np.arange(len(data.classes))
    result = metrics(z[data.n:] @ proto.T, data.y[data.n:], ids, data.labels[data.n:])
    if gates is not None:
        result['gate_mean'] = gates[data.n:].mean(0).cpu().tolist()
        result['gate_top1_fraction'] = (torch.bincount(gates[data.n:].argmax(1), minlength=gates.shape[1])/len(gates[data.n:])).cpu().tolist()
    return result, proto


class Recorder:
    def __init__(self, directory, args):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.history = []
        self.writer = None
        if not args.no_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(directory / 'tensorboard'))
            except ImportError:
                print('TensorBoard unavailable; using JSON histories', flush=True)

    def record(self, step, values):
        self.history.append({'step': step, **values})
        write_json(self.directory / 'history.json', self.history)
        if self.writer:
            def emit(prefix, obj):
                if isinstance(obj, dict):
                    for k,v in obj.items():
                        emit(f'{prefix}/{k}', v)
                elif isinstance(obj, (int,float)):
                    self.writer.add_scalar(prefix, obj, step)
            emit('metrics', values)
            self.writer.flush()

    def checkpoint(self, filename, model, optimizer, **extra):
        save(self.directory / filename, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), **extra})

    def close(self):
        if self.writer:
            self.writer.close()


class Stopper:
    def __init__(self, patience, delta):
        self.patience, self.delta = patience, delta
        self.best, self.anchor, self.bad, self.epoch = -float('inf'), -float('inf'), 0, 0

    def update(self, value, epoch):
        if not np.isfinite(value):
            raise ValueError('Non-finite monitor')
        improved = value > self.best
        if improved:
            self.best, self.epoch = value, epoch
        if value > self.anchor + self.delta:
            self.anchor, self.bad = value, 0
        else:
            self.bad += 1
        return improved, self.bad >= self.patience


def epoch_args(p):
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--lr-patience', type=int, default=3)
    p.add_argument('--fixed-budget', action='store_true', help='Disable early stopping and adaptive LR for matched compute')
    return p


def validate_epochs(args):
    if min(args.epochs,args.patience,args.lr_patience) < 1 or args.min_delta < 0:
        raise ValueError('Invalid epoch settings')


def summarise(output, results):
    summary = {}
    for arm in results[0]:
        values = [r[arm] for r in results]
        summary[arm] = {k: {'mean': float(np.mean([v[k] for v in values])), 'std': float(np.std([v[k] for v in values], ddof=1)) if len(values)>1 else 0.0} for k in ('top_1','top_5','top_10','mrr','macro_top_1')}
    write_json(output / 'summary.json', {'per_seed': results, 'aggregate': summary, 'partition': 'validation'})
    print(json.dumps(summary, indent=2), flush=True)
