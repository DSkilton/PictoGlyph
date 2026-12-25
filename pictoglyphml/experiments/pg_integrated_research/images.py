"""P18 on manuscript photographs with a frozen NCA and a train-only retrieval bank."""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from ..pg_contextual_research.hiragana import RELEASE_SHA
from ..pg_extended_research.baseline import GlyphCNN
from ..pg_extended_research.common import load_release, safe_image
from ..pg_spatial_research.models import GridRestorer, composite
from ..pg_spatial_research.recognition.__main__ import _device_lock
from ..pg_spatial_research.recognition.evaluation import _load
from ..pg_spatial_research.restore import Glyphs
from ..pg_spatial_research.robustness.masks import mask_damage
from ..pg_spatial_research.robustness.source import prepare
from .design import fingerprint
from .reasoning import fields


class Pause(Exception):
    pass


def _unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def _decode(label):
    return chr(int(label.split('U+')[-1], 16))


class Bank:
    def __init__(self, counts, sums, names, contexts, val, seed):
        if not names:
            raise ValueError('Empty image reference bank')
        index = {r['group']: i for i, r in enumerate(contexts)}
        subset = [index[name] for name in names]
        self.centres = _unit(sums[subset].sum(axis=0)).astype('f')
        train = counts[subset]
        self.seen = train.sum(0) > 0
        self.total = int(train.sum())
        prior = train.sum(0) + 1.
        prior /= prior.sum()
        profiles = [set(fields(contexts[i])) for i in subset]
        shuffle = np.random.default_rng(seed).permutation(len(subset))
        self.adjust = {}
        for q in val:
            keys = set(fields(q))
            weight = np.array([len(keys & known) for known in profiles], dtype=float)
            def score(w):
                vote = w @ train + 100*prior
                return np.clip(np.log(vote / vote.sum() / prior), -2, 2)
            self.adjust[q['group']] = score(weight), score(weight[shuffle])

    def predict(self, queries, before, after, vectors):
        sim = _unit(vectors) @ self.centres.T
        sim[:, ~self.seen] = -np.inf
        centred = sim - sim[:, self.seen].mean(1, keepdims=True)
        decision = after + 3.0*np.where(self.seen, centred, 0.)
        adjustment, shuffled = np.stack([self.adjust[q['group']] for q in queries], axis=1)
        combined = decision + .35*adjustment
        def confidence(x):
            return 1 / np.exp(x-x.max(1, keepdims=True)).sum(1)
        accept = confidence(after) > confidence(before)
        result = combined.argmax(1)
        return dict(prototype=sim.argmax(1), restored=after.argmax(1), restored_retrieval=decision.argmax(1),
                    shuffled=(decision+.35*shuffled).argmax(1), integrated=result,
                    confidence_only=np.where(accept, after.argmax(1), before.argmax(1)),
                    gated_integrated=np.where(accept & (result == sim.argmax(1)), result, before.argmax(1)))


def _batches(rows, settings, pause, offset=0):
    dataset = Glyphs(rows, settings['image_root'], settings['size'])
    for start in range(0, len(rows), settings['batch_size']):
        if pause.exists():
            raise Pause
        part = rows[start:start + settings['batch_size']]
        for row in part:
            safe_image(settings['image_root'], row)
        batch = torch.stack([dataset[i][0] for i in range(start, start+len(part))])
        yield part, batch, torch.arange(offset+start, offset+start+len(part))


def _infer(cnn, images):
    logits, embeddings = cnn((1-images).expand(-1, 3, -1, -1).contiguous())
    if not torch.isfinite(logits).all() or not torch.isfinite(embeddings).all():
        raise ValueError('Non-finite classifier evidence')
    return logits.cpu().numpy(), embeddings.cpu().numpy()


def _build(folder, train, contexts, classes, dim, cnn, settings, run, pause):
    names = {r['group']: i for i, r in enumerate(contexts)}
    sums = np.zeros((len(names), len(classes), dim), 'd')
    counts = np.zeros(sums.shape[:2], dtype=np.int64)
    for rows, inputs, ids in _batches(train, settings, pause):
        _, vectors = _infer(cnn, inputs.to(run['device']))
        for row, v in zip(rows, _unit(vectors)):
            i, j = names[row['group']], classes[row['label']]
            sums[i, j] += v
            counts[i, j] += 1
        if (int(ids[-1])+1) % 8192 < len(rows):
            print(f"Reference bank · {int(ids[-1])+1:,}/{len(train):,}", flush=True)
    np.savez(folder/'references.npz', counts=counts, sums=sums)
    return dict(train=len(train), labels=len(classes), groups=len(names))


def _measures(truth, pred, before, groups, pilot, seen):
    correct = pred == truth
    old = before == truth
    rates = {g: float(correct[groups == g].mean()) for g in sorted(set(groups))}
    return dict(top1=float(correct.mean()), fixed=int((correct & ~old).sum()), broken=int((old & ~correct).sum()),
                equal_group_top1=float(np.mean(list(rates.values()))), by_group=rates, pilot_top1=float(correct[:pilot].mean()),
                remaining_top1=float(correct[pilot:].mean()) if len(truth)>pilot else None,
                bank_supported=int(((truth >= 0) & seen[truth]).sum()))


def _eval(folder, model, cnn, banks, validation, classes, settings, run, pause, pilot, shape, seed, anchor):
    rng = torch.Generator(device=run['device']).manual_seed(run['update_seed'])
    predictions = {k: [] for k in banks}
    def paired_batches():
        yield from _batches(validation[:pilot], settings, pause)
        yield from _batches(validation[pilot:], settings, pause, pilot)
    for rows, ink, ids in paired_batches():
        obs, mask = mask_damage(ink, ids, run['mask_seed'], .4, shape)
        obs, mask = obs.to(run['device']), mask.to(run['device'])
        restored = composite(model(obs, mask, steps=16, generator=rng), obs, mask)
        if not torch.equal(restored*(1-mask), obs) or not torch.isfinite(restored).all():
            raise ValueError('Invalid restoration or altered visible pixels')
        clean, _ = _infer(cnn, ink.to(run['device']))
        damaged, _ = _infer(cnn, obs)
        after, vectors = _infer(cnn, restored)
        for name, bank in banks.items():
            result = bank.predict(rows, damaged, after, vectors)
            predictions[name].append(dict(result, clean=clean.argmax(1), damaged=damaged.argmax(1)))
    truth = np.array([classes.get(r['label'], -1) for r in validation])
    groups = np.array([r['group'] for r in validation])
    outputs = {}
    for name, chunks in predictions.items():
        data = {key: np.concatenate([p[key] for p in chunks]) for key in chunks[0]}
        if anchor is not None:
            for key in ('damaged', 'restored', 'clean'):
                if not np.array_equal(data[key][:pilot], anchor[key]):
                    raise ValueError(f'Original square replay disagrees on {key} for seed {seed}')
        scores = {key: _measures(truth, pred, data['damaged'], groups, pilot, banks[name].seen)
                  for key, pred in data.items()}
        outputs[name] = dict(status='COMPLETE', metric='image_top1', n=len(truth), value=scores['integrated']['top1'],
                             baseline=scores['damaged']['top1'], validation_keys_sha256=fingerprint([r['id'] for r in validation]),
                             train_images=banks[name].total, supported=scores['integrated']['bank_supported'],
                             pilot=pilot, ablations=scores, shape=shape, seed=seed, ratio=.4, replay=anchor is not None,
                             note='Frozen CNN and NCA 8→16. Only the retrieval and catalogue reference bank changes. Simulated damage.')
        np.savez(folder/(name+'.npz'), truth=truth, groups=groups, **data)
    return dict(arms=outputs)


@torch.inference_mode()
def run(recognition, output, arms, val, seed, shapes, task, release_sha=RELEASE_SHA, decode=_decode):
    pause = output / 'PAUSE'
    inputs, run, _, anchors, _ = prepare(recognition, release_sha)
    plan, prior, classes, dim = inputs
    settings = plan['settings']
    records = load_release(settings['manifest'], release_sha)
    contexts = arms['full']
    train = [r for r in records if r['partition'] == 'train' and r['label']]
    ids = {r['id'] for r in prior}
    validation = prior + [r for r in records if r['partition'] == 'validation' and r['id'] not in ids]
    for cohort, meta in ((train, contexts), (validation, val)):
        if Counter((r['group'], decode(r['label'])) for r in cohort) != Counter(
                (r['group'], t) for r in meta for t in r['tokens']):
            raise ValueError('Catalogue counts do not match approved photographic cohort')
    del records
    names = {key: [r['group'] for r in rows] for key, rows in arms.items()}
    if not all(set(k) <= set(names['full']) for k in names.values()):
        raise ValueError('Unexpected reference groups')
    device = run['device']
    print(f'Checking shared {device} lock · {len(train):,} training and {len(validation):,} validation images', flush=True)
    with _device_lock(device, settings, pause) as ready:
        if not ready:
            raise Pause
        cnn = _load(GlyphCNN(len(classes), dim), run['classifier'], run['classifier_sha256'], device)
        task(output, 'bank', lambda dst: _build(dst, train, contexts, classes, dim, cnn, settings, run, pause))
        with np.load(output/'bank/references.npz', allow_pickle=False) as data:
            counts, sums = data['counts'], data['sums']
        banks = {k: Bank(counts, sums, v, contexts, val, seed) for k, v in names.items()}
        results = {}
        for job in plan['jobs']:
            if (job['model'], job['steps']) != ('nca', 8):
                continue
            name = job['name']
            model = _load(GridRestorer(stochastic=True), run['queue']/name, run['weights'][name], device)
            for shape in shapes:
                if pause.exists():
                    raise Pause
                key = f"image-{shape}-s{job['seed']}"
                anchor = anchors[name, .4, 16] if shape == 'square' else None
                results[key] = task(output, key, lambda dst: _eval(dst, model, cnn, banks, validation, classes,
                                     settings, run, pause, len(prior), shape, job['seed'], anchor))['arms']
        if not results:
            raise ValueError('No eligible NCA 8-step checkpoints')
        return results
