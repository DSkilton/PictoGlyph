"""P21. Cross-fit expert gates on saved, paired Hiragana development predictions."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from ..pg_contextual_research.hiragana import CONTEXT_SHA, RELEASE_SHA
from ..pg_extended_research.common import HEX, csv_write, verify
from ..pg_integrated_research.design import fingerprint

EXPERTS = ('integrated', 'restored', 'prototype', 'damaged', 'restored_retrieval')
SAVED = (*EXPERTS, 'confidence_only', 'gated_integrated', 'shuffled', 'clean')
GATES = ('constant_gate', 'agreement_gate', 'shape_gate', 'adaptive_gate')


def _read(path):
    data = json.loads(path.read_text(encoding='utf8'))
    if data.get('reserved_test_evaluated') is not False:
        raise ValueError(f'Unknown or non-development scope in {path}')
    return data


def _load(path, meta, expected):
    verify(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ('groups', 'truth', *SAVED)}
    for field, values in data.items():
        if values.shape != (meta['n'],) or not len(values):
            raise ValueError(f'Invalid dimensions for {field} in {path}')
        if field == 'groups':
            if values.dtype.kind != 'U' or (values == '').any():
                raise ValueError('Missing manuscript identity')
        elif values.dtype.kind not in 'iu' or (values < (-1 if field == 'truth' else 0)).any():
            raise ValueError(f'Invalid class IDs for {field} in {path}')
    for key in SAVED:
        correct, old = data[key] == data['truth'], data['damaged'] == data['truth']
        score = meta['ablations'][key]
        if (float(correct.mean()), int((correct & ~old).sum()), int((old & ~correct).sum())) != (
                score['top1'], score['fixed'], score['broken']):
            raise ValueError(f'P18 scores disagree with {path} for {key}')
    if not np.all((data['confidence_only'] == data['damaged']) | (data['confidence_only'] == data['restored'])):
        raise ValueError('Invalid confidence rule')
    return data


def _inputs(root):
    config, state = _read(root / 'run.json'), _read(root / 'summary.json')
    if state['status'] not in ('FINISHED', 'FINISHED_WITH_ERRORS') or not state['image_evaluation_requested']:
        raise ValueError('A finished P18 image run is required')
    source = state['sources']['hiragana']
    if (source['release_sha256'], source['context_sha256']) != (RELEASE_SHA, CONTEXT_SHA):
        raise ValueError('Unexpected Hiragana release or metadata')
    studies = {k:v for k,v in state['studies'].items() if k.startswith('image-')}
    if not studies or set(studies) != {p.name for p in root.glob('image-*') if p.is_dir()}:
        raise ValueError('Incomplete image studies')
    banks = [f'selected-{int(s)}' for s in config['samples']] + ['full']
    if len(banks) < 2 or len(set(banks)) != len(banks):
        raise ValueError('Expected distinct selected and full reference banks')
    aligned, identity, jobs = {}, None, {}
    values = {arm: [] for arm in banks}
    for name, study in sorted(studies.items()):
        if not re.fullmatch(r'image-(square|crack|scratch|erosion|edge)-s[0-9]+', name):
            raise ValueError(f'Unexpected task {name}')
        folder = root / name
        verify(folder / 'results.json', (root / (name+'.sha256')).read_text().strip())
        saved = _read(folder / 'results.json')
        if set(study) != set(banks) or set(saved['arms']) != set(banks) or set(saved['checksums']) != {a+'.npz' for a in banks}:
            raise ValueError(f'Incomplete bank coverage in {name}')
        for arm in banks:
            meta = saved['arms'][arm]
            if meta != study[arm]['P18'] or meta['status'] != 'COMPLETE' or meta['metric'] != 'image_top1':
                raise ValueError(f'Inconsistent P18 results for {name}/{arm}')
            shape, seed = meta['shape'], meta['seed']
            if name != f'image-{shape}-s{seed}' or meta['ratio'] != .4:
                raise ValueError('Inconsistent damage settings')
            key = (meta['validation_keys_sha256'], meta['n'], meta['pilot'], study[arm]['validation'])
            identity = identity or key
            if key != identity or not HEX.fullmatch(key[0]):
                raise ValueError('Unmatched validation rows')
            data = _load(folder / (arm+'.npz'), meta, saved['checksums'][arm+'.npz'])
            for field, scope in [('truth', 'all'), ('groups', 'all'), ('clean', 'all'), ('damaged', shape),
                                 ('restored', name), ('confidence_only', name)]:
                if not np.array_equal(data[field], aligned.setdefault((field, scope), data[field])):
                    raise ValueError(f'Unmatched {field} in {name}/{arm}')
            if study[arm]['train'] != aligned.setdefault(('train', arm), study[arm]['train']):
                raise ValueError('Reference groups changed across settings')
            jobs[name] = (shape, seed)
            values[arm].append(np.column_stack([data[k] for k in SAVED]))
    shapes = set(config['shapes'])
    seeds = {s for _,s in jobs.values()}
    if set(jobs.values()) != {(shape,s) for shape in shapes for s in seeds}:
        raise ValueError('Incomplete damage or restoration seed coverage')
    groups = aligned['groups','all']
    if fingerprint(sorted(set(groups))) != identity[3]['group_sha256'] or len(set(groups)) != identity[3]['groups']:
        raise ValueError('Unexpected manuscript cohort')
    return values, list(jobs.values()), aligned['truth','all'], groups, identity, {a:aligned['train',a] for a in banks}


def _patterns(votes, confidence, shapes):
    """Compress repeated input signatures without inspecting targets or class identities."""
    a, b = np.triu_indices(len(EXPERTS), 1)
    pairs = votes[:,a] == votes[:,b]
    changed = confidence != votes[:,EXPERTS.index('damaged')]
    bits = np.column_stack([pairs, changed])
    codes = (bits.astype(np.int32) @ (1 << np.arange(bits.shape[1]))) + (shapes << bits.shape[1])
    _, first, index = np.unique(codes, return_index=True, return_inverse=True)
    agreement = bits[first]
    damage = np.eye(shapes.max()+1)[shapes[first]]
    features = np.stack([np.column_stack([np.ones(len(first)), agreement * use_votes, damage * use_shape])
                         for use_votes, use_shape in [(0,0), (1,0), (0,1), (1,1)]])
    same = votes[first,:,None] == votes[first,None,:]
    return features, same, index.ravel()


def _crossfit(votes, confidence, shapes, groups, truth, device):
    """Fit all held-out manuscript folds and ablations together, with independent parameters."""
    import torch

    features, same, index = _patterns(votes, confidence, shapes)
    g, p, m = groups.max()+1, len(same), len(EXPERTS)
    if g < 2:
        raise ValueError('Need at least two validation manuscripts for cross-fitting')
    correct = votes == truth[:,None]
    informative = correct.any(1) & ~correct.all(1)
    key = (groups*p + index)*m + correct.argmax(1)
    counts = np.bincount(key[informative], minlength=g*p*m).reshape(g,p,m)
    train = counts.sum(axis=0, keepdims=True) - counts
    x = torch.as_tensor(features[:,None], dtype=torch.float32, device=device)
    matches = torch.as_tensor(same, dtype=x.dtype, device=device)
    support = torch.as_tensor(train, dtype=x.dtype, device=device)
    totals = support.sum(dim=(-1,-2)).clamp_min(1)
    theta = torch.zeros(len(GATES), int(g), x.shape[-1], m, device=device, dtype=x.dtype, requires_grad=True)
    optim = torch.optim.Adam([theta], lr=.08)
    def masses():
        weights = (x @ theta).softmax(dim=-1)
        return (weights[...,None,:]*matches).sum(dim=-1)
    for _ in range(80):
        optim.zero_grad(set_to_none=True)
        nll = -(support*masses().clamp_min(1e-10).log()).sum(dim=(-1,-2))/totals
        loss = nll + .001*theta.square().sum(dim=(-1,-2))
        loss.sum().backward()
        optim.step()
    with torch.no_grad():
        scores = masses().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('Invalid gate weights')
    chosen = scores.argmax(-1)[:,groups,index]
    predictions = {name:votes[np.arange(len(votes)), selected] for name,selected in zip(GATES,chosen)}
    predictions['majority'] = votes[np.arange(len(votes)), same.sum(-1).argmax(-1)[index]]
    return predictions, train.sum((1,2)).tolist(), theta[-1].detach().cpu().numpy()


def _coefficients(arm, names, shape_names, coefficients):
    a, b = np.triu_indices(len(EXPERTS), 1)
    pairs = [f'{EXPERTS[i]}_agrees_{EXPERTS[j]}' for i,j in zip(a,b)]
    features = ['intercept', *pairs, 'confidence_switched', *(f'damage_{s}' for s in shape_names)]
    for manuscript, fold in zip(names, coefficients, strict=True):
        for feature, weights in zip(features, fold, strict=True):
            yield dict(arm=arm, held_out=manuscript, feature=feature, **dict(zip(EXPERTS,weights.tolist())))


def _score(prediction, truth, reference, groups):
    ok, old = prediction == truth, reference == truth
    return dict(top1=float(ok.mean()), fixed=int((ok & ~old).sum()), broken=int((old & ~ok).sum()),
                equal_group_top1=float(np.mean(np.bincount(groups, weights=ok) / np.bincount(groups))))


def run(integrated, device, seed, output):
    banks, jobs, targets, manuscripts, identity, descriptions = _inputs(Path(integrated))
    group_names, ids = np.unique(manuscripts, return_inverse=True)
    groups, truth = np.tile(ids.ravel(), len(jobs)), np.tile(targets, len(jobs))
    shape_names, damage = np.unique([s for s,_ in jobs], return_inverse=True)
    shapes = np.repeat(damage.ravel(), len(targets))
    rows, result, coefficients = [], {}, []
    for arm, cases in banks.items():
        print(f'P21 · {arm} · {len(jobs)} paired settings · {len(group_names)} held-out manuscripts · {device}', flush=True)
        values = np.concatenate(cases)
        predictions = dict(zip(SAVED, values.T))
        votes = values[:,:len(EXPERTS)]
        fitted, support, weights = _crossfit(votes, predictions['confidence_only'], shapes, groups, truth, device)
        coefficients.extend(_coefficients(arm, group_names, shape_names, weights))
        predictions.update(fitted)
        reference, gate = predictions['integrated'], predictions['adaptive_gate']
        ablations = {k:_score(v, truth, reference, groups) for k,v in predictions.items()}
        by_shape, by_manuscript = {}, {}
        for i,shape in enumerate(shape_names):
            which = shapes == i
            for method,pred in predictions.items():
                r = _score(pred[which],truth[which],reference[which],groups[which])
                rows.append(dict(arm=arm,shape=shape,method=method,predictions=int(which.sum()),**r))
                by_shape.setdefault(str(shape), {})[method] = r
        for i,group in enumerate(group_names):
            mask = groups == i
            by_manuscript[str(group)] = dict(train_informative=support[i], n=int((ids == i).sum()),
                top1=float((gate[mask] == truth[mask]).mean()), baseline=float((reference[mask] == truth[mask]).mean()))
        result[arm] = dict(P21=dict(status='COMPLETE', metric='image_gate_top1', n=len(targets), predictions=len(truth),
            value=ablations['adaptive_gate']['top1'], baseline=ablations['integrated']['top1'],
            validation_keys_sha256=identity[0], validation=identity[3], train=descriptions[arm], pilot=identity[2],
            experts=EXPERTS, restoration_seeds=sorted({s for _,s in jobs}), ratio=.4, device=str(device),
            ablations=ablations, by_shape=by_shape, by_manuscript=by_manuscript,
            note='Exploratory leave-one-validation-manuscript-out gate vs frozen P18 integrated. Uses known synthetic damage shape, expert agreement and saved confidence switches. No clean input, raw logits or reserved test. Counts include repeated settings.'))
    csv_write(Path(output)/'image-gates.csv',rows,list(rows[0]))
    csv_write(Path(output)/'image-coefficients.csv',coefficients,list(coefficients[0]))
    return result
