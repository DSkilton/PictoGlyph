import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from pictoglyphml.datasets.label_review import MAPPING, codepoints, digest
from pictoglyphml.datasets.modern_cohort import ARCHIVE, COLLECTION, PUBLISHER_SHA256, parse_member, reserved_evidence
from pictoglyphml.training.queue.integrity import now
from pictoglyphml.datasets.release_preparation import FIELDS, PARTITIONS

JOB_ID = 'modern-cnn'
DRAFT_SHA256 = '08cadbd7f19a205fbfec7a86a70674b972f5a6fce00a9c00033a7427cd4fed9f'
DRAFT_LABEL_SHA256 = 'cb63d777ab035cc514f182c4cf661609bcc59efa9925e765475e4051c36a522e'
REVIEW_CSV_SHA256 = '595f22eb8a0017f6cb2f0d4728f69783759b4390b763ee304b4b23b69d5ab3ba'
REVIEW_HTML_SHA256 = 'e8e676b75519b625a8dee13a4f779b4dd2dcedf4e7df78961dd44f46b6b4caee'
RECOVERY_REPORT_SHA256 = 'a438a2c38903745c5120ff4781853545281a6a7147b6417aa287e7b9cff64d85'
RECOVERY_HASHES_SHA256 = '9bbc90c992a6770231b9646c86e5e9939cc13225363240e1a2af91c3f945f43f'
EXPECTED_COUNTS = {'train': 70337, 'validation': 7818, 'test': 13800}
APPROVAL_SCOPE = 'Local MSc publisher-labelled Devanagari visual classification benchmark; no redistribution of source images.'
LIMITATIONS = ['Class-level source label and Unicode mapping review, not independent expert verification of every image.', 'Groups are exact-image hash proxies, not verified writer or document identities.', 'Exact-byte checks cover known audited sources and reserved images, not all possible near-duplicates or unsupported containers.', 'No canonical PostgreSQL identity or observation records are created.', 'Test images are reserved for final evaluation and must not be used for fitting or model selection.']


def checked_review(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(MAPPING) or {row['source_label'] for row in rows} != set(MAPPING):
        raise ValueError('Review must contain the exact 46 source classes')
    result = {}
    for row in rows:
        label = row['source_label']
        glyph = MAPPING[label]
        if row['candidate_glyph'] != glyph or row['candidate_codepoints'] != codepoints(glyph) or not row['evidence'].strip():
            raise ValueError(f'Identity mapping differs from reviewed proposal: {label}')
        result[label] = row
    return result


def approved_rows(manifest, review, forbidden):
    counts, class_counts = Counter(), Counter()
    ids, hashes, members = set(), set(), set()
    rows = []
    with manifest.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS) <= set(reader.fieldnames or []):
            raise ValueError('Draft fields missing')
        for row in reader:
            label, part, sha = row['label'], row['partition'], row['sha256']
            source_part, source_label = parse_member(row['source_member'])
            if label not in review or part not in PARTITIONS or row['training_approved'] != 'false' or row['source_collection'] != COLLECTION or row['source_archive'] != ARCHIVE or row['source_label'] != source_label or label != f'{COLLECTION}:{source_label}' or row['source_partition'] != source_part or (part == 'test') != (source_part == 'test'):
                raise ValueError('Draft row does not match approved scope or publisher split')
            if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha) or row['id'] != f'{COLLECTION}:{sha}' or row['group'] != f'sha256:{sha}' or row['group_basis'] != 'EXACT_IMAGE_HASH_PROXY_NOT_WRITER' or row['image_path'] != f'images/{sha[:2]}/{sha}.png':
                raise ValueError('Invalid image identity or grouping')
            if row['id'] in ids or sha in hashes or row['source_member'] in members or (part != 'test' and sha in forbidden):
                raise ValueError('Duplicate or reserved learning record')
            if row['licence'] != 'CC BY 4.0' or row['source_url'] != 'https://doi.org/10.24432/C5XS53' or not row['attribution'].strip():
                raise ValueError('Missing publisher attribution or inconsistent rights')
            ids.add(row['id']); hashes.add(sha); members.add(row['source_member'])
            counts[part] += 1
            class_counts[label, part] += 1
            rows.append(dict(row, training_approved='true', identity_status='PUBLISHER_CLASS_UNICODE_MAPPING_REVIEWED', reviewed_unicode=MAPPING[label], reviewed_codepoints=codepoints(MAPPING[label])))
    if dict(counts) != EXPECTED_COUNTS or any(class_counts[label, part] != int(review[label][part]) for label in review for part in PARTITIONS):
        raise ValueError('Partition or class counts differ from reviewed release')
    return rows, dict(counts)


def run(release, review, recovered, output, reviewer):
    release, review, recovered, output = (Path(p).resolve() for p in (release, review, recovered, output))
    if not reviewer.strip() or output.exists() or any(output.is_relative_to(p) for p in (release, review, recovered)):
        raise ValueError('Reviewer and new output directory outside frozen inputs required')
    manifest, summary, labels = (release / name for name in ('candidate-release.csv', 'summary.json', 'label-review.csv'))
    review_csv, review_html = review / 'label-candidates.csv', review / 'label-review.html'
    recovery_summary, recovery_hashes = recovered / 'summary.json', recovered / 'reserved-hashes.csv.gz'
    pins = {manifest: DRAFT_SHA256, labels: DRAFT_LABEL_SHA256, review_csv: REVIEW_CSV_SHA256, review_html: REVIEW_HTML_SHA256, recovery_summary: RECOVERY_REPORT_SHA256, recovery_hashes: RECOVERY_HASHES_SHA256}
    if any(digest(path) != expected for path, expected in pins.items()):
        raise ValueError('Evidence differs from the exact release and review approved in conversation')
    draft = json.loads(summary.read_text(encoding='utf-8'))
    if draft['status'] != 'RELEASE_DRAFT_REVIEW_REQUIRED' or draft['training_approved'] is not False or draft['manifest_sha256'] != DRAFT_SHA256 or draft['label_review_sha256'] != DRAFT_LABEL_SHA256 or draft['archive_sha256'] != PUBLISHER_SHA256 or draft['counts'] != EXPECTED_COUNTS:
        raise ValueError('Draft summary differs from reviewed release')
    pins[summary] = digest(summary)
    for path, expected in draft['input_sha256'].items():
        path = Path(path)
        if path in pins and pins[path] != expected:
            raise ValueError('Conflicting evidence fingerprints')
        pins[path] = expected
    if any(digest(path) != expected for path, expected in pins.items()):
        raise ValueError('Upstream evidence changed')
    recovery, forbidden, errors = reserved_evidence(recovered)
    if recovery['status'] != 'RESERVED_HASH_AUDIT_COMPLETE' or errors or recovery['counts']['unresolved'] or recovery['modern_train_validation_overlap_hashes'] or recovery['reserved_hashes_sha256'] != RECOVERY_HASHES_SHA256:
        raise ValueError('Reserved benchmark audit not complete or overlaps remain')
    mappings = checked_review(review_csv)
    rows, counts = approved_rows(manifest, mappings, forbidden)
    if any(digest(path) != expected for path, expected in pins.items()):
        raise ValueError('Evidence changed during approval')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.approved-release-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'release'
        stage.mkdir()
        approved = stage / 'manifest.csv'
        with approved.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        evidence = {'status': 'APPROVED_LOCAL_BENCHMARK', 'job_id': JOB_ID, 'reviewer': reviewer, 'reviewer_role': 'Project researcher, lecturer and MSc student (self-confirmed)', 'approved_at': now(), 'training_approved': True, 'manifest_sha256': digest(approved), 'image_root': str(release), 'counts': counts, 'scope': APPROVAL_SCOPE, 'checks': dict.fromkeys(('rights', 'canonical_labels', 'provenance_groups', 'cross_source_duplicates', 'reserved_holdouts', 'cohort_scope'), True), 'evidence': 'Explicit operator approval of the pinned class-level review and local benchmark scope. Checks attest acceptance within the stated scope, not expert annotation, writer-disjointness or universal duplicate exclusion.', 'check_scope': {'rights': 'CC BY 4.0 with attribution; local training only.', 'canonical_labels': '46 reviewed Unicode mappings; database identity registration pending.', 'provenance_groups': 'Exact-image hash proxies accepted for this baseline, not writer groups.', 'cross_source_duplicates': 'Prior exact-byte alias audit and candidate exclusions; no near-duplicate guarantee.', 'reserved_holdouts': 'Recovered reserved checksum audit complete; publisher test preserved.', 'cohort_scope': APPROVAL_SCOPE}, 'input_sha256': {str(p): sha for p, sha in pins.items()}, 'limitations': LIMITATIONS}
        (stage / 'approval.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise ValueError('Output already exists')
        stage.rename(output)
    print(json.dumps({'status': evidence['status'], 'manifest': str(output / 'manifest.csv'), 'audit': str(output / 'approval.json'), 'manifest_sha256': evidence['manifest_sha256'], 'counts': counts, 'image_root': str(release), 'queue_approval_pending': True}, indent=2))
    return evidence


def main():
    parser = argparse.ArgumentParser(description='Freeze the explicitly reviewed Modern V1 local benchmark without altering its draft or image bytes.')
    for name in ('release', 'review', 'recovered', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reviewer', required=True)
    parser.add_argument('--confirm-local-training', action='store_true', required=True)
    args = parser.parse_args()
    run(args.release, args.review, args.recovered, args.output, args.reviewer)


if __name__ == '__main__':
    main()
