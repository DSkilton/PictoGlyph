import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(cache):
    profile = json.loads((cache / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    if key != hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest() or profile['split_sha256'] != sha(cache / 'split.csv'):
        raise ValueError('Cache profile or split hash mismatch')
    with (cache / 'split.csv').open(encoding='utf-8-sig', newline='') as f:
        all_rows = [r for r in csv.DictReader(f) if r['benchmark_status'] == 'ELIGIBLE']
    for field in ('sha256', 'source_document', 'document_component'):
        partitions = {}
        for row in all_rows:
            value = row[field]
            if not value or partitions.setdefault(value, row['partition']) != row['partition']:
                raise ValueError(f'Missing or cross-partition {field}: {value}')
    rows = [r for r in all_rows if r['partition'] in ('reference', 'validation')]
    rows.sort(key=lambda r: (r['partition'] != 'reference', r['sha256']))
    n = sum(r['partition'] == 'reference' for r in rows)
    if not 0 < n < len(rows):
        raise ValueError('Empty reference or validation partition')
    wanted = {r['sha256'] for r in rows}
    if len(wanted) != len(rows):
        raise ValueError('Repeated eligible checksums')
    with closing(sqlite3.connect((cache / 'embeddings.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        vectors = {h: np.frombuffer(v, dtype='<f4').copy() for h, v in conn.execute('SELECT checksum, vector FROM vectors WHERE profile=? AND variant=?', (key, 'rgb')) if h in wanted}
    x = np.stack([vectors[r['sha256']] for r in rows])
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Invalid cached vectors')
    classes = sorted({r['gardiner_label'] for r in rows[:n]})
    styles = sorted({r['style'] for r in rows[:n] if r['style'] and r['style'] != 'UNC'})
    if len(classes) < 2 or not styles:
        raise ValueError('Insufficient classes or metadata')
    class_ids = {v: i for i, v in enumerate(classes)}
    style_ids = {v: i for i, v in enumerate(styles)}
    y = np.array([class_ids.get(r['gardiner_label'], -1) for r in rows])
    m = np.zeros((len(rows), len(styles)), dtype=np.float32)
    for i, row in enumerate(rows):
        if row['style'] in style_ids:
            m[i, style_ids[row['style']]] = 1
    info = {'profile': key, 'split_sha256': profile['split_sha256'], 'reference': n, 'validation': len(rows) - n, 'classes': classes, 'style_vocabulary': styles, 'missing_style_reference': int((m[:n].sum(1) == 0).sum()), 'missing_style_validation': int((m[n:].sum(1) == 0).sum())}
    return torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(y), n, info, [r['gardiner_label'] for r in rows[n:]]


class Encoder(nn.Module):
    def __init__(self, inputs, width, classes):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Dropout(0.15), nn.Linear(width, 128))
        self.head = nn.Linear(128, classes, bias=False)

    def forward(self, x):
        z = F.normalize(self.body(x), dim=1)
        return z, 20 * F.linear(z, F.normalize(self.head.weight, dim=1))


def joint_input(x, m):
    return torch.cat((x, m * 0.5), dim=1)


def prototypes(z, y, classes, valid=None):
    if valid is not None:
        z, y = z[valid], y[valid]
    sums = torch.zeros((classes, z.shape[1]), device=z.device)
    sums.index_add_(0, y, z)
    counts = torch.bincount(y, minlength=classes)
    return F.normalize(sums, dim=1), counts > 0


def metrics(scores, y, labels):
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    match = order == y[:, None]
    ranks = torch.where(match.any(1), match.int().argmax(1) + 1, 0).cpu().numpy()
    groups = np.asarray(labels)
    return {'queries': len(ranks), 'unsupported': int((ranks == 0).sum()), **{f'top_{k}': float(((ranks > 0) & (ranks <= k)).mean()) for k in (1, 5, 10)}, 'mrr': float((1 / np.where(ranks > 0, ranks, np.inf)).mean()), 'macro_top_1': float(np.mean([(ranks[groups == label] == 1).mean() for label in np.unique(groups)]))}


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


class EarlyStopping:
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -float('inf')
        self.anchor = -float('inf')
        self.bad_epochs = 0
        self.best_epoch = None

    def update(self, value, epoch):
        if not np.isfinite(value):
            raise ValueError('Non-finite validation MRR')
        improved = value > self.best
        if improved:
            self.best, self.best_epoch = value, epoch
        if value > self.anchor + self.min_delta:
            self.anchor, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


def evaluate_model(name, model, x, m, y, n, labels, classes):
    model.eval()
    with torch.inference_mode():
        data = joint_input(x, m) if name == 'joint' else x if name == 'visual' else m
        z = model(data)[0]
        if name == 'context':
            proto, has = prototypes(z[:n], y[:n], classes, m[:n].any(1))
            selected = m[n:].any(1)
            if not selected.any():
                raise ValueError('No validation examples with known writing style; cannot monitor context encoder')
            scores = (z[n:][selected] @ proto.T).masked_fill(~has[None, :], -torch.inf)
            targets = y[n:][selected].clone()
            supported = (targets >= 0) & has[targets.clamp_min(0)]
            targets[~supported] = -1
            return metrics(scores, targets, np.asarray(labels)[selected.cpu().numpy()])
        proto, _ = prototypes(z[:n], y[:n], classes)
        return metrics(z[n:] @ proto.T, y[n:], labels)


def train_model(name, model, seed, x, m, y, n, labels, classes, args, device, directory, writer):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    rng = torch.Generator().manual_seed(seed)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='max', factor=0.5, patience=args.lr_patience, threshold=args.min_delta, threshold_mode='abs', min_lr=1e-6)
    stopper = EarlyStopping(args.patience, args.min_delta)
    count = torch.bincount(y[:n].cpu(), minlength=classes).float()
    weights = 1 / count[y[:n].cpu()]
    history = []
    stop_reason = 'max_epochs'
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, examples = 0.0, 0
        for batch in torch.multinomial(weights, n, replacement=True, generator=rng).split(256):
            batch = batch.to(device)
            xb, mb, target = x[batch], m[batch], y[batch]
            if name == 'joint':
                dropped = mb * (torch.rand((len(batch), 1), device=device) >= 0.15)
                data = joint_input(xb, dropped)
            elif name == 'context':
                present = mb.any(1)
                data, target = mb[present], target[present]
            else:
                data = xb
            if not len(target):
                continue
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(data)[1], target)
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite training loss: {name}, epoch {epoch}')
            loss.backward()
            optim.step()
            loss_sum += loss.item() * len(target)
            examples += len(target)
        if not examples:
            raise ValueError(f'No training examples for {name}')
        validation = evaluate_model(name, model, x, m, y, n, labels, classes)
        mrr = validation['mrr']
        improved, stop = stopper.update(mrr, epoch)
        lr_used = optim.param_groups[0]['lr']
        scheduler.step(mrr)
        record = {'epoch': epoch, 'train_loss': loss_sum / examples, 'training_examples': examples, 'validation': validation, 'lr_used': lr_used, 'lr_next': optim.param_groups[0]['lr'], 'best_epoch': stopper.best_epoch, 'best_mrr': stopper.best, 'epochs_without_significant_improvement': stopper.bad_epochs}
        history.append(record)
        checkpoint = {'seed': seed, 'model_name': name, 'epoch': epoch, 'model': model.state_dict(), 'optimizer': optim.state_dict(), 'scheduler': scheduler.state_dict(), 'early_stopping': vars(stopper).copy(), 'validation': validation}
        if improved:
            save_checkpoint(directory / 'best.pt', checkpoint)
        save_checkpoint(directory / 'latest.pt', checkpoint)
        write_json(directory / 'history.json', history)
        if writer is not None:
            writer.add_scalar(f'{name}/train_loss', record['train_loss'], epoch)
            writer.add_scalar(f'{name}/learning_rate', lr_used, epoch)
            for metric, value in validation.items():
                writer.add_scalar(f'{name}/validation/{metric}', value, epoch)
            writer.flush()
        print(f"seed={seed} model={name} epoch={epoch}/{args.epochs} loss={record['train_loss']:.5f} val_mrr={mrr:.5f} top1={validation['top_1']:.5f} best={stopper.best:.5f} patience={stopper.bad_epochs}/{args.patience} lr={lr_used:.2g}", flush=True)
        if stop:
            stop_reason = 'early_stopping'
            break
    best = torch.load(directory / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best['model'])
    model.eval()
    summary = {'epochs_ran': len(history), 'best_epoch': stopper.best_epoch, 'best_validation_mrr': stopper.best, 'stop_reason': stop_reason, 'monitor': 'validation prototype MRR (known-style queries only for context encoder)'}
    write_json(directory / 'training_summary.json', summary)
    print(f'seed={seed} model={name} {stop_reason}; restored epoch {stopper.best_epoch}', flush=True)
    return summary


def run(seed, x, m, y, n, labels, classes, args, device, output, writer_factory=None):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    joint = Encoder(x.shape[1] + m.shape[1], 256, classes).to(device)
    visual = Encoder(x.shape[1], 256, classes).to(device)
    context = Encoder(m.shape[1], 64, classes).to(device)
    models = {'joint': joint, 'visual': visual, 'context': context}
    seed_dir = output / f'seed-{seed}'
    seed_dir.mkdir()
    writer = writer_factory(log_dir=str(seed_dir / 'tensorboard')) if writer_factory else None
    training = {}
    try:
        for name, model in models.items():
            directory = seed_dir / name
            directory.mkdir()
            training[name] = train_model(name, model, seed, x, m, y, n, labels, classes, args, device, directory, writer)
    finally:
        if writer is not None:
            writer.close()
    with torch.inference_mode():
        j = joint(joint_input(x, m))[0]
        v = visual(x)[0]
        c = context(m)[0]
        pj, _ = prototypes(j[:n], y[:n], classes)
        pv, _ = prototypes(v[:n], y[:n], classes)
        pc, has_context = prototypes(c[:n], y[:n], classes, m[:n].any(1))
        pr, _ = prototypes(x[:n], y[:n], classes)
        sv = v[n:] @ pv.T
        sm = c[n:] @ pc.T
        available = m[n:].any(1)[:, None] & has_context[None, :]
        scores = {'raw_image_control': x[n:] @ pr.T, 'learned_image_control': sv, 'A_joint': j[n:] @ pj.T}
        for alpha in (0.05, 0.10, 0.25, 0.50):
            scores[f'B_late_{alpha:.2f}'] = torch.where(available, (1-alpha)*sv + alpha*sm, sv)
        results = {k: metrics(s, y[n:], labels) for k, s in scores.items()}
        save_checkpoint(output / f'seed-{seed}.pt', {'seed': seed, 'models': {k: v.state_dict() for k, v in models.items()}, 'prototypes': {'joint': pj.cpu(), 'visual': pv.cpu(), 'context': pc.cpu(), 'has_context': has_context.cpu()}, 'training': training})
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--min-delta', type=float, default=0.001)
    p.add_argument('--lr-patience', type=int, default=3)
    p.add_argument('--no-tensorboard', action='store_true')
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 42, 73])
    args = p.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.lr_patience < 0 or not 0 <= args.min_delta <= 1 or len(set(args.seeds)) != len(args.seeds):
        p.error('Positive epochs/patience, non-negative scheduler patience, min-delta in [0, 1] and distinct seeds required')
    writer_factory = None
    if not args.no_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer_factory = SummaryWriter
        except ImportError:
            print('TensorBoard unavailable; JSON histories will still be recorded. Install tensorboard to enable event logs.', flush=True)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x, m, y, n, info, labels = load_data(args.cache)
    x, m, y = F.normalize(x.to(device), dim=1), m.to(device), y.to(device)
    args.output.mkdir(parents=True, exist_ok=False)
    info.update({'epochs': args.epochs, 'patience': args.patience, 'min_delta': args.min_delta, 'lr_patience': args.lr_patience, 'tensorboard': writer_factory is not None, 'seeds': args.seeds, 'device': str(device), 'torch': str(torch.__version__), 'script_sha256': sha(Path(__file__)), 'evaluation': 'validation only', 'sampling': 'inverse class frequency with replacement', 'metadata': 'writing style only; UNC treated as missing', 'joint_metadata_scale': 0.5, 'joint_metadata_dropout': 0.15})
    write_json(args.output / 'configuration.json', info)
    print(json.dumps({k: v for k, v in info.items() if k != 'classes'}, indent=2), flush=True)
    results = {}
    for seed in args.seeds:
        results[str(seed)] = run(seed, x, m, y, n, labels, len(info['classes']), args, device, args.output, writer_factory)
        write_json(args.output / 'results.json', results)
        print(json.dumps(results[str(seed)], indent=2), flush=True)
    summary = {name: {metric: {'mean': float(np.mean([r[name][metric] for r in results.values()])), 'sd': float(np.std([r[name][metric] for r in results.values()]))} for metric in ('top_1', 'top_5', 'top_10', 'mrr', 'macro_top_1')} for name in next(iter(results.values()))}
    write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
