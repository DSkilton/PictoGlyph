import csv
import json
import re
import sys
from pathlib import Path
from .integrity import digest, now
from .models import JobStatus

REQUIRED_FIELDS = {'id', 'image_path', 'sha256', 'label', 'group', 'partition', 'material', 'representation', 'training_approved'}
PARTITIONS = {'train', 'validation', 'test'}
REVIEW_CHECKS = {'rights', 'canonical_labels', 'provenance_groups', 'cross_source_duplicates', 'reserved_holdouts', 'cohort_scope'}


def validate_manifest(path, root):
    ids, hashes, groups, counts, classes = set(), set(), {}, dict.fromkeys(sorted(PARTITIONS), 0), set()
    validation_classes = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_FIELDS <= set(reader.fieldnames or []):
            raise ValueError('Missing required release fields')
        for row in reader:
            if any(row.get(key) is None for key in REQUIRED_FIELDS):
                raise ValueError('Malformed release row')
            identifier, sha, group, part = row['id'], row['sha256'].lower(), row['group'], row['partition']
            if not all(row[key].strip() for key in ('id', 'image_path', 'label', 'group')) or not re.fullmatch(r'[0-9a-f]{64}', sha) or row['training_approved'].strip().lower() != 'true' or part not in PARTITIONS:
                raise ValueError(f'Invalid or unapproved record: {identifier}')
            if identifier in ids or sha in hashes or groups.setdefault(group, part) != part:
                raise ValueError(f'Duplicate ID/hash or group leakage: {identifier}')
            image = (root / row['image_path']).resolve()
            if not image.is_relative_to(root) or not image.is_file() or digest(image) != sha:
                raise ValueError(f'Missing, out-of-root or changed crop: {identifier}')
            ids.add(identifier)
            hashes.add(sha)
            counts[part] += 1
            if part == 'train':
                classes.add(row['label'])
            elif part == 'validation':
                validation_classes.add(row['label'])
    if not all(counts.values()) or len(classes) < 2:
        raise ValueError('All partitions and at least two training classes required')
    if not classes & validation_classes:
        raise ValueError('Validation must contain a supported training class')
    return counts


class ReleaseValidator:
    def __init__(self, configuration, registry):
        self.configuration = configuration
        self.registry = registry

    def approval(self, job, manifest, image_root, expected_sha, audit, reviewer):
        if job.status != JobStatus.PLANNED or job.trainer not in self.registry.modules:
            raise ValueError('Job must be PLANNED and have an implemented trainer')
        self.registry.validate_parameters(job.trainer, job.parameters)
        manifest, image_root, audit = (Path(p).resolve(strict=True) for p in (manifest, image_root, audit))
        if not reviewer.strip() or not image_root.is_dir() or not audit.is_file():
            raise ValueError('Reviewer, image root and audit evidence required')
        if not all(path.is_relative_to(self.configuration.root.parent) for path in (manifest, image_root, audit)):
            raise ValueError('Inputs must reside under configured PictoGlyph storage')
        expected_sha = expected_sha.lower()
        if digest(manifest) != expected_sha:
            raise ValueError('Manifest checksum mismatch')
        audit_sha = digest(audit)
        evidence = json.loads(audit.read_text(encoding='utf-8'))
        if not isinstance(evidence, dict):
            raise ValueError('Audit must be a JSON object')
        checks = evidence.get('checks', {})
        if evidence.get('manifest_sha256') != expected_sha or evidence.get('reviewer') != reviewer or evidence.get('training_approved') is not True or not isinstance(checks, dict) or not all(checks.get(key) is True for key in REVIEW_CHECKS) or not str(evidence.get('evidence', '')).strip() or evidence.get('job_id') != job.id:
            raise ValueError('Audit must explicitly attest job, manifest, reviewer and all required eligibility checks')
        counts = validate_manifest(manifest, image_root)
        if digest(manifest) != expected_sha or digest(audit) != audit_sha:
            raise ValueError('Approval inputs changed during validation')
        return {'version': 2, 'manifest': str(manifest), 'image_root': str(image_root), 'manifest_sha256': expected_sha, 'audit': str(audit), 'audit_sha256': audit_sha, 'reviewer': reviewer, 'counts': counts, 'code_sha256': self.registry.snapshot(job.trainer), 'repository': str(self.configuration.repository), 'python': str(Path(sys.executable).resolve()), 'approved_at': now()}

    def verify(self, job):
        approval = job.approval or {}
        if approval.get('version') != 2:
            raise ValueError('Legacy or missing approval; reset approval and review again')
        if approval['repository'] != str(self.configuration.repository) or approval['python'] != str(Path(sys.executable).resolve()) or approval['code_sha256'] != self.registry.snapshot(job.trainer):
            raise ValueError('Approved source or Python executable changed; reset approval and review again')
        if digest(approval['manifest']) != approval['manifest_sha256'] or digest(approval['audit']) != approval['audit_sha256']:
            raise ValueError('Approved release or audit changed')
