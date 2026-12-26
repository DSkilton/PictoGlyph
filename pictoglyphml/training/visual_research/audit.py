from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from pictoglyphml.training.visual_research.data import sha256

import numpy as np


def normalise(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError('Expected finite 2D embeddings')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero-norm embedding')
    return vectors / norms


def audit(rows, vectors, query_partition='validation', reference_partition='train', seed=17, max_per_cell=20):
    vectors = normalise(vectors)
    if len(rows) != len(vectors) or max_per_cell < 1:
        raise ValueError('Invalid row count or sample cap')
    if query_partition == reference_partition:
        raise ValueError('Query and reference partitions must differ')
    refs = np.array([i for i, r in enumerate(rows) if r['partition'] == reference_partition])
    queries = [i for i, r in enumerate(rows) if r['partition'] == query_partition]
    if not len(refs) or not queries:
        raise ValueError('Missing queries or references')
    rng = np.random.default_rng(seed)
    labels = np.array([rows[i]['label'] for i in refs])
    materials = np.array([rows[i]['material'].strip().casefold() for i in refs])
    groups = np.array([rows[i]['group'] for i in refs])
    known = lambda x: x not in ('', 'unknown', 'uncertain', 'not recorded', 'n/a', 'none')
    names = ('same_sign_same_material', 'same_sign_different_material', 'different_sign_same_material', 'different_sign_different_material')
    pairs, rankings, margins, cross_ranks = [], [], [], []
    for i in queries:
        q = rows[i]
        valid = groups != q['group']
        score = np.clip(vectors[refs] @ vectors[i], -1, 1)
        order = np.flatnonzero(valid)[np.argsort(-score[valid], kind='stable')]
        if not len(order):
            continue
        match = labels == q['label']
        hits = np.flatnonzero(match[order])
        rank = int(hits[0])+1 if len(hits) else 0
        rankings.append({'query_id': q['id'], 'label': q['label'], 'material': q['material'], 'top_id': rows[refs[order[0]]]['id'], 'top_score': float(score[order[0]]), 'rank': rank})
        material = q['material'].strip().casefold()
        if not known(material):
            continue
        valid &= np.array([known(m) for m in materials])
        same = materials == material
        cross_order = order[valid[order] & ~same[order]]
        if len(cross_order):
            hits = np.flatnonzero(match[cross_order])
            cross_ranks.append(int(hits[0])+1 if len(hits) else 0)
        cells = [np.flatnonzero(valid & m) for m in (match & same, match & ~same, ~match & same, ~match & ~same)]
        sampled = []
        for name, candidates in zip(names, cells):
            chosen = rng.choice(candidates, min(len(candidates), max_per_cell), replace=False)
            sampled.append(chosen)
            for j in chosen:
                pairs.append({'query_id': q['id'], 'reference_id': rows[refs[j]]['id'], 'cell': name, 'cosine': float(score[j])})
        if len(sampled[1]) and len(sampled[2]):
            margins.append(float(score[sampled[1]].mean() - score[sampled[2]].mean()))
    summaries = {}
    for name in names:
        values = defaultdict(list)
        for p in pairs:
            if p['cell'] == name:
                values[p['query_id']].append(p['cosine'])
        means = [np.mean(v) for v in values.values()]
        summaries[name] = {'pairs': sum(map(len, values.values())), 'queries': len(means), 'mean_query_cosine': float(np.mean(means)) if means else None}
    n = len(rankings)
    result = {'queries': n, 'unsupported_queries': sum(r['rank']==0 for r in rankings), 'top_1': sum(r['rank']==1 for r in rankings)/n if n else None, 'top_5': sum(0<r['rank']<=5 for r in rankings)/n if n else None, 'mrr': sum(1/r['rank'] for r in rankings if r['rank'])/n if n else None, 'cells': summaries, 'paired_cross_material_margin': float(np.mean(margins)) if margins else None, 'paired_queries': len(margins), 'cross_material_queries': len(cross_ranks), 'cross_material_unsupported': sum(r==0 for r in cross_ranks), 'cross_material_top_1': sum(r==1 for r in cross_ranks)/len(cross_ranks) if cross_ranks else None, 'cross_material_mrr': sum(1/r for r in cross_ranks if r)/len(cross_ranks) if cross_ranks else None, 'seed': seed, 'max_per_cell_per_query': max_per_cell, 'query_partition': query_partition, 'reference_partition': reference_partition, 'note': 'Exploratory descriptive statistics, not independent pair observations or causal proof. Only independently verified physical material labels should populate material; representation is separate.'}
    return result, pairs, rankings


def write_report(output, result, pairs, rankings):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'metrics.json').write_text(json.dumps(result, indent=2))
    for name, values, fields in [('pairs', pairs, ['query_id','reference_id','cell','cosine']), ('rankings', rankings, ['query_id','label','material','top_id','top_score','rank'])]:
        with (output/f'{name}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells = list(result['cells'])
    data = [[p['cosine'] for p in pairs if p['cell']==name] for name in cells]
    nonempty = [(name, v) for name, v in zip(cells, data) if v]
    fig, ax = plt.subplots(figsize=(9, 5))
    if nonempty:
        ax.boxplot([v for _, v in nonempty], tick_labels=[n.replace('_','\n') for n, _ in nonempty], showfliers=False)
        ax.set_ylabel('Cosine similarity')
    else:
        ax.text(.5,.5,'No verified material comparisons available',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('Sign identity vs material (sampled pairs)')
    fig.tight_layout()
    fig.savefig(output/'material_similarity.png', dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--vectors', type=Path, required=True, help='NPZ with ids (strings) and vectors (2D numeric array)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=17)
    args = p.parse_args()
    with args.manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate manifest IDs')
    with np.load(args.vectors, allow_pickle=False) as z:
        ids = z['ids'].astype(str).tolist()
        if len(set(ids)) != len(ids) or len(ids) != len(z['vectors']):
            raise ValueError('Invalid vector IDs')
        lookup = {key: i for i, key in enumerate(ids)}
        selected = [r for part in ('train','validation') for r in rows if r['partition']==part]
        missing = [r['id'] for r in selected if r['id'] not in lookup]
        if missing:
            raise ValueError(f'Missing vectors: {len(missing)}')
        vectors = z['vectors'][[lookup[r['id']] for r in selected]]
    result, pairs, rankings = audit(selected, vectors, seed=args.seed)
    result.update(manifest_sha256=sha256(args.manifest), vectors_sha256=sha256(args.vectors))
    write_report(args.output, result, pairs, rankings)


if __name__ == '__main__':
    main()
