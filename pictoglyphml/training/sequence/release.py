"""Create a frozen sequence release from explicit human-reviewed decisions."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from .intake import write_json
from .pilot import CHECKS, PARTITIONS, digest, load_release


def publish(candidates, review, output):
    candidates, review = candidates.resolve(strict=True), review.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output.is_relative_to(candidates.parent) or output.is_relative_to(review.parent):
        raise ValueError('Choose a fresh release directory outside both evidence directories')
    candidate_sha, review_sha = digest(candidates), digest(review)
    decisions = json.loads(review.read_text(encoding='utf-8'))
    if not isinstance(decisions, dict) or decisions.get('candidate_sha256') != candidate_sha or decisions.get('training_approved') is not True or not isinstance(decisions.get('reviewer'), str) or not decisions['reviewer'].strip() or not all(decisions.get('checks', {}).get(k) is True for k in CHECKS):
        raise ValueError('Explicit reviewed, hash-matched decisions and all required checks are necessary')
    included = decisions.get('approved_ids')
    mapping = decisions.get('group_assignments')
    if not isinstance(included, list) or not included or not all(isinstance(v, str) and v.strip() for v in included) or len(set(included)) != len(included) or not isinstance(mapping, dict):
        raise ValueError('Explicit unique approved IDs and reviewed group mapping required')
    approved, seen, image_groups, used_groups, rows = set(included), set(), {}, set(), []
    for raw in candidates.read_text(encoding='utf-8').splitlines():
        r = json.loads(raw)
        identifier = r['id']
        if identifier in seen:
            raise ValueError('Duplicate candidate ID')
        seen.add(identifier)
        if identifier not in approved:
            continue
        provisional = r['provisional_group']
        assignment = mapping.get(provisional)
        if not isinstance(assignment, dict):
            raise ValueError(f'Missing reviewed group assignment: {provisional}')
        group, partition = assignment.get('group'), assignment.get('partition')
        if not isinstance(group, str) or not group.strip() or partition not in PARTITIONS:
            raise ValueError(f'Invalid reviewed assignment: {provisional}')
        source_split = r.get('source_split')
        allowed = {None: set(PARTITIONS), 'train': {'train', 'validation'}, 'validation': {'validation'}, 'test': {'test'}}
        if source_split not in allowed or partition not in allowed[source_split]:
            raise ValueError('Published source partition cannot be reassigned to an incompatible partition')
        image = r.get('image_sha256')
        if not isinstance(image, str) or not image or image_groups.setdefault(image, (group, partition)) != (group, partition):
            raise ValueError('Identical image assigned to different reviewed groups or partitions')
        if r.get('reading_order_verified') is not False or r.get('training_approved') is not False:
            raise ValueError('Expected unapproved candidate evidence')
        used_groups.add(provisional)
        rows.append({'id': identifier, 'group': group, 'partition': partition, 'signs': r['signs'], 'source': r['source'], 'reading_order_verified': True, 'context': r.get('context', {}), 'candidate_evidence': {'annotation_sha256': r['annotation_sha256'], 'image_sha256': image, 'declared_direction': r['declared_direction'], 'provisional_group': provisional, 'source_split': source_split}})
    if not approved <= seen or set(mapping) != used_groups:
        raise ValueError('Unknown approved IDs or unused group assignments')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sequence-release-', dir=output.parent) as temp:
        stage = Path(temp) / 'release'
        stage.mkdir()
        release = stage / 'sequences.jsonl'
        with release.open('w', encoding='utf-8') as stream:
            for r in rows:
                stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n')
        approval = {'training_approved': True, 'reviewer': decisions['reviewer'], 'checks': {k: decisions['checks'][k] for k in CHECKS}, 'sha256': digest(release), 'candidate_sha256': candidate_sha, 'review_sha256': review_sha, 'implementation_sha256': digest(Path(__file__)), 'notes': 'Review attestations supplied by reviewer, not inferred by software.'}
        write_json(stage / 'approval.json', approval)
        (stage / 'review.json').write_bytes(review.read_bytes())
        checked = load_release(release, stage / 'approval.json')
        if digest(candidates) != candidate_sha or digest(review) != review_sha or digest(stage / 'review.json') != review_sha:
            raise ValueError('Input evidence changed during publication')
        report = {'rows': len(checked), 'partitions': {p: {'sequences': sum(r['partition'] == p for r in checked), 'groups': len({r['group'] for r in checked if r['partition'] == p})} for p in PARTITIONS}, 'sha256': approval['sha256'], 'approval_sha256': digest(stage / 'approval.json'), 'test_evaluated': False, 'training_approved': True}
        write_json(stage / 'summary.json', report)
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.candidates, args.review, args.output), indent=2))


if __name__ == '__main__':
    main()
