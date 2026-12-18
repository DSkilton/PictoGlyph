"""Bounded Latin transcription pilot: draft group split, similarity review and explicit release approval."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .intake import write_json
from .lire import Groups
from .pilot import CHECKS, PARTITIONS, digest, load_release


def rank(seed, purpose, key):
    return hashlib.sha256(f'{seed}:{purpose}:{key}'.encode()).hexdigest()


def load_candidates(path):
    seen, texts, aliases = set(), {}, {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            identifier, group, signs = r['id'], r['provisional_group'], r['signs']
            if not isinstance(identifier, str) or not identifier.startswith('lire:') or identifier in seen or not isinstance(group, str) or not group.startswith('lire:component:'):
                raise ValueError('Invalid or duplicate LIRE candidate ID/group')
            if r.get('training_approved') is not False or r.get('reading_order_verified') is not False or not isinstance(signs, list) or not 3 <= len(signs) <= 256 or any(not isinstance(s, str) or len(s) != 1 or not 'A' <= s <= 'Z' for s in signs):
                raise ValueError(f'Invalid candidate sequence: {identifier}')
            if r.get('source') != 'https://doi.org/10.5281/zenodo.7577788' or r.get('context', {}).get('language') != 'Latin':
                raise ValueError('Unexpected transcription source or language')
            context = r['context']
            a, b = context.get('date_start'), context.get('date_end')
            if type(a) is not int or type(b) is not int or not -10000 <= a <= b <= 10000:
                raise ValueError('Invalid dating interval')
            text = ''.join(signs)
            if texts.setdefault(text, group) != group:
                raise ValueError('Exact normalised text occurs in different candidate groups')
            for key, value in r['source_aliases'].items():
                if value is not None and aliases.setdefault((key, value), group) != group:
                    raise ValueError('Source alias occurs in different candidate groups')
            seen.add(identifier)
            yield r


def similar_pairs(rows, threshold):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize

    texts = [''.join(r['signs']) for r in rows]
    matrix = normalize(CountVectorizer(analyzer='char', ngram_range=(3, 4), lowercase=False, binary=True, dtype='float64').fit_transform(texts))
    for start in range(0, len(rows), 128):
        scores = (matrix[start:start + 128] @ matrix.T).tocoo()
        for i, j, score in zip(scores.row, scores.col, scores.data):
            i, j = start + int(i), int(j)
            if i < j and score >= threshold - 1e-12:
                yield i, j, float(score)


def partition_components(rows, seed, threshold):
    groups = Groups()
    for r in rows:
        groups.root(r['provisional_group'])
    pairs = []
    for i, j, score in similar_pairs(rows, threshold):
        a, b = rows[i], rows[j]
        groups.join(a['provisional_group'], b['provisional_group'])
        pairs.append({'id_a': a['id'], 'id_b': b['id'], 'cosine': score})
    for r in rows:
        r['group'] = groups.root(r['provisional_group'])
    keys = sorted({r['group'] for r in rows}, key=lambda g: (rank(seed, 'split', g), g))
    if len(keys) < 3:
        raise ValueError('Fewer than three independent draft components')
    held = max(1, len(keys) // 10)
    assignments = {g: ('test' if i < held else 'validation' if i < 2 * held else 'train') for i, g in enumerate(keys)}
    for r in rows:
        r['proposed_partition'] = assignments[r['group']]
    return pairs


def draft(candidates, output, limit=3000, seed=17, threshold=.85):
    candidates, output = candidates.resolve(strict=True), output.resolve()
    if not 3 <= limit <= 10000 or not math.isfinite(threshold) or not 0 < threshold <= 1 or output.exists() or output.is_relative_to(candidates.parent):
        raise ValueError('Invalid pilot settings or output directory')
    before = digest(candidates)
    summary = json.loads((candidates.parent / 'summary.json').read_text())
    if summary.get('candidates_sha256') != before or summary.get('training_approved') is not False:
        raise ValueError('Candidate evidence checksum or approval state mismatch')
    representatives, counts = {}, Counter()
    for r in load_candidates(candidates):
        g = r['provisional_group']
        counts[g] += 1
        current = representatives.get(g)
        if current is None or (rank(seed, 'representative', r['id']), r['id']) < (rank(seed, 'representative', current['id']), current['id']):
            representatives[g] = r
    if sum(counts.values()) != summary['candidate_rows'] or len(counts) != summary['provisional_groups'] or digest(candidates) != before:
        raise ValueError('Candidate inventory changed or differs from summary')
    selected = sorted(representatives, key=lambda g: (rank(seed, 'sample', g), g))[:limit]
    rows = [representatives[g] for g in selected]
    pairs = partition_components(rows, seed, threshold)
    report = {'candidate_sha256': before, 'source_sha256': summary['source_sha256'], 'seed': seed, 'requested_groups': limit, 'selected_rows': len(rows), 'selected_original_groups': len(selected), 'final_components': len({r['group'] for r in rows}), 'similar_pairs': len(pairs), 'similarity': 'binary character 3-4 gram cosine', 'threshold': threshold, 'largest_source_groups': counts.most_common(10), 'partitions': {}, 'training_approved': False, 'test_evaluated': False, 'limitations': ['One hash-selected representative per provisional source component; not a representative population estimate.', 'Near-duplicate screening is exhaustive within this bounded sample for the stated cosine rule only; other forms of duplication may remain.', 'Group components are not verified physical artefacts. The test partition is a proposed internal holdout, not a published benchmark.', 'Cross-corpus reserved holdout reconciliation, source semantics and rights review are outstanding.']}
    for p in PARTITIONS:
        subset = [r for r in rows if r['proposed_partition'] == p]
        report['partitions'][p] = {'rows': len(subset), 'groups': len({r['group'] for r in subset}), 'letters': sum(len(r['signs']) for r in subset), 'region_available': sum(r['context'].get('region') is not None for r in subset), 'material_available': sum(r['context'].get('material') is not None for r in subset)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.lire-draft-', dir=output.parent) as folder:
        stage = Path(folder) / 'draft'
        stage.mkdir()
        with (stage / 'draft.jsonl').open('w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
        with (stage / 'similar_pairs.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['id_a', 'id_b', 'cosine'])
            writer.writeheader()
            writer.writerows(pairs)
        report.update(draft_sha256=digest(stage / 'draft.jsonl'), similar_pairs_sha256=digest(stage / 'similar_pairs.csv'), implementation_sha256=digest(Path(__file__)))
        write_json(stage / 'summary.json', report)
        write_json(stage / 'review-template.json', {'draft_sha256': report['draft_sha256'], 'similar_pairs_sha256': report['similar_pairs_sha256'], 'reviewer': '', 'training_approved': False, 'approve_all_remaining_rows': False, 'excluded_ids': [], 'checks': dict.fromkeys(CHECKS, False), 'evidence': dict.fromkeys(CHECKS, ''), 'notes': 'Only attest to checks actually performed. Reading order refers to transcription token order, not visual hieroglyph order; canonical signs refers to the declared character tokenisation.'})
        if output.exists() or digest(candidates) != before:
            raise ValueError('Output exists or candidate evidence changed')
        os.rename(stage, output)
    return report


def publish(draft_dir, review, output):
    draft_dir, review, output = draft_dir.resolve(strict=True), review.resolve(strict=True), output.resolve()
    if output.exists() or output.is_relative_to(draft_dir):
        raise ValueError('Release must be a fresh directory outside draft evidence')
    path, pairs = draft_dir / 'draft.jsonl', draft_dir / 'similar_pairs.csv'
    before = {'draft_sha256': digest(path), 'similar_pairs_sha256': digest(pairs)}
    report = json.loads((draft_dir / 'summary.json').read_text())
    review_sha = digest(review)
    decision = json.loads(review.read_text(encoding='utf-8'))
    if any(report.get(k) != v or decision.get(k) != v for k, v in before.items()) or decision.get('training_approved') is not True or decision.get('approve_all_remaining_rows') is not True or not str(decision.get('reviewer', '')).strip() or not all(decision.get('checks', {}).get(k) is True and isinstance(decision.get('evidence', {}).get(k), str) and decision['evidence'][k].strip() for k in CHECKS):
        raise ValueError('Explicit hash-matched reviewer approval and evidence for every check required')
    excluded = decision.get('excluded_ids')
    if not isinstance(excluded, list) or not all(isinstance(v, str) for v in excluded) or len(excluded) != len(set(excluded)):
        raise ValueError('Invalid excluded IDs')
    excluded = set(excluded)
    rows, seen, groups, original = [], set(), {}, {}
    for line in path.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        identifier, group, partition = r['id'], r['group'], r['proposed_partition']
        if identifier in seen or partition not in PARTITIONS or groups.setdefault(group, partition) != partition or original.setdefault(r['provisional_group'], group) != group or r.get('training_approved') is not False or r.get('reading_order_verified') is not False:
            raise ValueError('Invalid draft grouping or approval state')
        seen.add(identifier)
        if identifier not in excluded:
            rows.append({'id': identifier, 'group': group, 'partition': partition, 'signs': r['signs'], 'source': r['source'], 'reading_order_verified': True, 'context': r['context'], 'candidate_evidence': {'list_id': r['list_id'], 'source_aliases': r['source_aliases'], 'provisional_group': r['provisional_group'], 'representation': 'normalised editorial Latin transcription'}})
    if not excluded <= seen or len(seen) != report['selected_rows']:
        raise ValueError('Draft inventory or exclusions mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.lire-release-', dir=output.parent) as folder:
        stage = Path(folder) / 'release'
        stage.mkdir()
        release = stage / 'sequences.jsonl'
        with release.open('w', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
        approval = {'sha256': digest(release), 'training_approved': True, 'reviewer': decision['reviewer'], 'checks': decision['checks'], 'review_sha256': review_sha, **before, 'source_sha256': report['source_sha256'], 'candidate_sha256': report['candidate_sha256'], 'implementation_sha256': digest(Path(__file__))}
        write_json(stage / 'approval.json', approval)
        (stage / 'review.json').write_bytes(review.read_bytes())
        load_release(release, stage / 'approval.json')
        result = {'rows': len(rows), 'excluded_rows': len(excluded), 'partitions': dict(Counter(r['partition'] for r in rows)), 'sha256': approval['sha256'], 'approval_sha256': digest(stage / 'approval.json'), 'test_evaluated': False, 'training_approved': True}
        write_json(stage / 'summary.json', result)
        if output.exists() or digest(review) != review_sha or digest(stage / 'review.json') != review_sha or digest(path) != before['draft_sha256'] or digest(pairs) != before['similar_pairs_sha256']:
            raise ValueError('Output exists or input evidence changed')
        os.rename(stage, output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    d = sub.add_parser('draft')
    d.add_argument('--candidates', type=Path, required=True)
    d.add_argument('--output', type=Path, required=True)
    d.add_argument('--limit', type=int, default=3000)
    d.add_argument('--seed', type=int, default=17)
    d.add_argument('--threshold', type=float, default=.85)
    p = sub.add_parser('publish')
    p.add_argument('--draft', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = draft(args.candidates, args.output, args.limit, args.seed, args.threshold) if args.command == 'draft' else publish(args.draft, args.review, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
