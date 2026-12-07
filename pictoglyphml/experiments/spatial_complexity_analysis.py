from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VERSION = '1.0.0'
EXPERIMENTS = Path('/mnt/e/ml/experiments/pictoglyph')
CONVENTION = 'raw-raster-top-left-xyxy-half-open-assumed'
DECISIONS = {'ACCEPT', 'REJECT', 'UNCERTAIN'}
STRATA = ('EASY', 'MODERATE', 'COMPLEX')
MAX_BYTES = 128 * 1024**2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    with path.open('rb') as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f'Input exceeds size limit: {path}')
    return data


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_index(rows, key, name):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, f'Duplicate {name}: {identity}')
        result[identity] = row
    return result


def source_key(record):
    s = record['source']
    return (s['sha256'], s['record_index'], s['line_index'], s['sign_index'])


def manifest_key(row):
    return (row['annotation_sha256'], int(row['record_index']), int(row['line_index']), int(row['sign_index']))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def valid_box(box, width, height):
    return len(box) == 4 and all(type(x) is int for x in box) and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def pair_metrics(a, b):
    overlap = intersection(a, b)
    dx = max(0, a[0] - b[2], b[0] - a[2])
    dy = max(0, a[1] - b[3], b[1] - a[3])
    return overlap / (area(a) + area(b) - overlap), overlap / min(area(a), area(b)), math.hypot(dx, dy)


def difficulty(overlap_smaller, gap, outside, overlap_threshold, gap_threshold):
    if outside > 0 or overlap_smaller >= overlap_threshold:
        return 'COMPLEX'
    if overlap_smaller > 0 or (gap is not None and gap <= gap_threshold):
        return 'MODERATE'
    return 'EASY'


def load_inputs(pilot, labels_path, manifest_path=None):
    raw = {name: read_bytes(pilot / name) for name in ('summary.json', 'review_packet.json', 'staged_annotations.jsonl')}
    summary = json.loads(raw['summary.json'])
    packet = json.loads(raw['review_packet.json'])
    stage_sha, packet_sha = sha(raw['staged_annotations.jsonl']), sha(raw['review_packet.json'])
    require(summary['version'] == packet['version'] == '1.1.0', 'Expected E05 v1.1.0 inputs')
    require(summary['coordinate_convention'] == CONVENTION, 'Unexpected coordinate convention')
    require(stage_sha == summary['stage_sha256'] == packet['stage_sha256'], 'Stage checksum mismatch')
    require(packet_sha == summary['packet_sha256'], 'Packet checksum mismatch')
    manifest_path = manifest_path or Path(summary['manifest_path'])
    manifest_raw = read_bytes(manifest_path)
    manifest_sha = sha(manifest_raw)
    require(manifest_sha == summary['manifest_sha256'] == packet['manifest_sha256'], 'Manifest checksum mismatch')
    csv.field_size_limit(32 * 1024**2)
    reader = csv.DictReader(io.StringIO(manifest_raw.decode('utf-8-sig'), newline=''))
    required = {'dataset', 'level', 'annotation_sha256', 'record_index', 'line_index', 'sign_index', 'image_sha256', 'x1', 'y1', 'x2', 'y2', 'status', 'error'}
    require(required.issubset(reader.fieldnames or []), 'Unexpected manifest schema')
    counts, expected, manifest_signs, line_keys = Counter(), Counter(), {}, set()
    for row in reader:
        require(row['dataset'] == 'MEH' and row['level'] in {'page', 'line', 'sign'}, 'Unexpected manifest row')
        counts[row['level']] += 1
        if row['level'] == 'line':
            key = (row['annotation_sha256'], int(row['record_index']), int(row['line_index']))
            require(key not in line_keys, 'Duplicate manifest line key')
            line_keys.add(key)
        if row['level'] == 'sign':
            key = manifest_key(row)
            expected[key[:3]] += 1
            require(key not in manifest_signs, 'Duplicate manifest sign key')
            manifest_signs[key] = row
    require(dict(counts) == summary['source_level_counts'], 'Manifest level count mismatch')
    records = unique_index((json.loads(line) for line in raw['staged_annotations.jsonl'].splitlines()), lambda r: r['annotation_id'], 'annotation ID')
    require(len(records) == summary['eligible_signs'], 'Eligible count mismatch')
    unique_index(records.values(), source_key, 'staged source key')
    for r in records.values():
        k = source_key(r)
        require(k in manifest_signs and k[:3] in line_keys, 'Unknown staged source key')
        row = manifest_signs[k]
        image = r['image']
        require(r['dataset'] == 'MEH' and r['coordinate_convention'] == CONVENTION and r['source']['manifest_sha256'] == manifest_sha, 'Staged provenance mismatch')
        require(row['status'] == 'SOURCE_PROVIDED_UNVERIFIED' and not row['error'], 'Flagged manifest sign in stage')
        require(image['sha256'] == row['image_sha256'] and r['box'] == [int(row[c]) for c in ('x1', 'y1', 'x2', 'y2')], 'Stage/manifest sign mismatch')
        require(valid_box(r['box'], image['width'], image['height']) and valid_box(r['line_box'], image['width'], image['height']), 'Invalid staged geometry')
        require(r['databaseImportApproved'] is False and r['trainingDataApproved'] is False, 'Unexpected approval state')
    items = unique_index(packet['items'], lambda r: r['annotation_id'], 'packet item')
    require(len(items) == summary['sampled_signs'] and set(items) <= set(records), 'Packet membership mismatch')
    for identity, item in items.items():
        r = records[identity]
        require(item['box'] == r['box'] and item['line_box'] == r['line_box'] and (item['width'], item['height']) == (r['image']['width'], r['image']['height']), 'Packet geometry mismatch')
    labels_raw = read_bytes(labels_path)
    labels_sha = sha(labels_raw)
    labels = json.loads(labels_raw)
    require(labels['version'] == packet['version'] and labels['packet_sha256'] == packet_sha, 'Labels packet mismatch')
    decisions = labels['decisions']
    require(isinstance(decisions, dict) and decisions and set(decisions) <= set(items), 'Invalid label membership')
    require(all(v['decision'] in DECISIONS for v in decisions.values()), 'Unknown decision')
    evaluation = pilot / ('evaluation-' + labels_sha[:16])
    report_raw = read_bytes(evaluation / 'summary.json')
    report = json.loads(report_raw)
    require(report['version'] == packet['version'] and report['labels_sha256'] == labels_sha and report['packet_sha256'] == packet_sha, 'Evaluation identity mismatch')
    reviewed_raw = read_bytes(evaluation / 'reviewed_annotations.jsonl')
    reviewed = unique_index((json.loads(line) for line in reviewed_raw.splitlines()), lambda r: r['annotation_id'], 'reviewed annotation')
    require(set(reviewed) == set(decisions), 'Evaluation membership mismatch')
    require(report['reviewed'] == len(reviewed) and report['unreviewed_sample'] == len(items) - len(reviewed) and report['decisions'] == dict(Counter(v['decision'] for v in decisions.values())), 'Evaluation counts mismatch')
    blocked = 0
    for identity, r in reviewed.items():
        original = records[identity]
        require(all(r[k] == original[k] for k in ('image', 'source', 'box', 'line_box', 'coordinate_convention')), 'Reviewed geometry/source mismatch')
        review = r['review']
        require(review['labels_sha256'] == labels_sha and review['packet_sha256'] == packet_sha and all(review[k] == decisions[identity][k] for k in ('decision', 'note', 'reviewed_at')), 'Reviewed decision mismatch')
        require(r['reverification_status'] in {'VERIFIED_BYTES', 'BLOCKED'}, 'Unknown reverification state')
        blocked += r['reverification_status'] == 'BLOCKED'
    require(blocked == report['blocked_review_records'], 'Blocked review count mismatch')
    provenance = {'pilot_summary_sha256': sha(raw['summary.json']), 'pilot_code_sha256': summary['code_sha256'], 'stage_sha256': stage_sha, 'packet_sha256': packet_sha, 'manifest_sha256': manifest_sha, 'labels_sha256': labels_sha, 'evaluation_summary_sha256': sha(report_raw), 'reviewed_annotations_sha256': sha(reviewed_raw)}
    return records, reviewed, expected, line_keys, provenance


def analyse(records, reviewed, expected, line_keys, overlap_threshold=0.15, gap_threshold=0.15):
    require(0 < overlap_threshold <= 1 and 0 <= gap_threshold < math.inf, 'Invalid thresholds')
    groups = defaultdict(list)
    for r in records.values():
        groups[source_key(r)[:3]].append(r)
    signs, lines = [], []
    for key in sorted(line_keys | set(expected)):
        group = sorted(groups[key], key=lambda r: r['source']['sign_index'])
        count = len(group)
        missing = expected[key] - count
        require(missing >= 0, 'Stage has more signs than manifest')
        line_id = sha(json.dumps(key, separators=(',', ':')).encode())
        if not group:
            lines.append({'line_id': line_id, 'annotation_sha256': key[0], 'record_index': key[1], 'line_index': key[2], 'image_sha256': '', 'source_signs': expected[key], 'staged_signs': 0, 'excluded_signs': missing, 'difficulty': 'NOT_ASSESSED', 'curriculum_status': 'HOLD_NO_ELIGIBLE_SIGNS'})
            continue
        line_box = group[0]['line_box']
        image_sha = group[0]['image']['sha256']
        require(all(r['line_box'] == line_box and r['image']['sha256'] == image_sha for r in group), 'Inconsistent line group')
        require(count <= 2000, 'Line exceeds pairwise analysis safety limit')
        boxes = [r['box'] for r in group]
        areas = [area(b) for b in boxes]
        median_area = statistics.median(areas)
        max_iou, max_smaller = [0.0]*count, [0.0]*count
        nearest = [None]*count
        neighbours = [0]*count
        overlapping_pairs = 0
        for i in range(count):
            for j in range(i+1, count):
                iou, smaller, gap = pair_metrics(boxes[i], boxes[j])
                overlapping_pairs += smaller > 0
                for k in (i, j):
                    max_iou[k] = max(max_iou[k], iou)
                    max_smaller[k] = max(max_smaller[k], smaller)
                    nearest[k] = gap if nearest[k] is None else min(nearest[k], gap)
                    neighbours[k] += smaller > 0
        line_signs = []
        for i, r in enumerate(group):
            identity = r['annotation_id']
            review = reviewed.get(identity)
            decision = review['review']['decision'] if review else 'UNREVIEWED'
            verified = review['reverification_status'] if review else 'NOT_REVERIFIED'
            outside = 1 - intersection(boxes[i], line_box) / areas[i]
            gap = None if nearest[i] is None else nearest[i] / math.sqrt(areas[i])
            stratum = difficulty(max_smaller[i], gap, outside, overlap_threshold, gap_threshold)
            item = {'annotation_id': identity, 'line_id': line_id, 'image_sha256': image_sha, 'sign_index': r['source']['sign_index'], 'line_signs': count, 'line_excluded_signs': missing, 'max_iou': max_iou[i], 'max_intersection_over_smaller': max_smaller[i], 'overlapping_neighbours': neighbours[i], 'nearest_gap_px': nearest[i], 'nearest_gap_normalized': gap, 'relative_area': areas[i] / median_area, 'outside_parent_fraction': outside, 'difficulty': stratum, 'review_decision': decision, 'review_reverification': verified}
            signs.append(item)
            line_signs.append(item)
        stratum = max((r['difficulty'] for r in line_signs), key=STRATA.index)
        review_counts = Counter(r['review_decision'] for r in line_signs)
        if missing:
            status = 'HOLD_INCOMPLETE_SOURCE_LINE'
        elif any(r['review_reverification'] == 'BLOCKED' for r in line_signs):
            status = 'HOLD_BLOCKED_REVIEW'
        elif review_counts['REJECT'] or review_counts['UNCERTAIN']:
            status = 'HOLD_GEOMETRY_REVIEW'
        elif any(r['outside_parent_fraction'] > 0 for r in line_signs):
            status = 'HOLD_PARENT_BOUNDARY_REVIEW'
        else:
            status = 'PROPOSED_NOT_APPROVED'
        lines.append({'line_id': line_id, 'annotation_sha256': key[0], 'record_index': key[1], 'line_index': key[2], 'image_sha256': image_sha, 'source_signs': expected[key], 'staged_signs': count, 'excluded_signs': missing, 'overlapping_pairs': overlapping_pairs, 'overlap_pair_fraction': overlapping_pairs / (count*(count-1)/2) if count > 1 else None, 'box_area_sum_over_line_area': sum(areas)/area(line_box), 'signs_per_megapixel': count*1_000_000/area(line_box), 'max_iou': max(max_iou), 'max_intersection_over_smaller': max(max_smaller), 'min_normalized_gap': min((r['nearest_gap_normalized'] for r in line_signs if r['nearest_gap_normalized'] is not None), default=None), 'accepted': review_counts['ACCEPT'], 'rejected': review_counts['REJECT'], 'uncertain': review_counts['UNCERTAIN'], 'unreviewed': review_counts['UNREVIEWED'], 'difficulty': stratum, 'curriculum_status': status})
    return signs, lines


def summarize(signs, lines):
    eligible_reviews = [r for r in signs if r['review_reverification'] == 'VERIFIED_BYTES']
    comparison = []
    for stratum in STRATA:
        selected = [r for r in eligible_reviews if r['difficulty'] == stratum]
        counts = Counter(r['review_decision'] for r in selected)
        definite = counts['ACCEPT'] + counts['REJECT']
        comparison.append({'difficulty': stratum, 'reviewed': len(selected), 'accepted': counts['ACCEPT'], 'rejected': counts['REJECT'], 'uncertain': counts['UNCERTAIN'], 'accepted_fraction_all': counts['ACCEPT']/len(selected) if selected else None, 'accepted_fraction_definite': counts['ACCEPT']/definite if definite else None})
    medians = []
    for decision in sorted(DECISIONS):
        selected = [r for r in eligible_reviews if r['review_decision'] == decision]
        result = {'decision': decision, 'count': len(selected)}
        for name in ('max_iou', 'max_intersection_over_smaller', 'nearest_gap_normalized', 'relative_area', 'outside_parent_fraction'):
            values = [r[name] for r in selected if r[name] is not None]
            result[name + '_median'] = statistics.median(values) if values else None
            result[name + '_n'] = len(values)
        medians.append(result)
    return {'staged_signs': len(signs), 'source_lines': len(lines), 'lines_with_staged_signs': sum(r['staged_signs'] > 0 for r in lines), 'excluded_source_signs': sum(r['excluded_signs'] for r in lines), 'sign_difficulty': dict(Counter(r['difficulty'] for r in signs)), 'line_difficulty': dict(Counter(r['difficulty'] for r in lines)), 'curriculum_status': dict(Counter(r['curriculum_status'] for r in lines)), 'proposed_lines_by_difficulty': dict(Counter(r['difficulty'] for r in lines if r['curriculum_status'] == 'PROPOSED_NOT_APPROVED')), 'review_decisions': dict(Counter(r['review_decision'] for r in signs if r['review_decision'] != 'UNREVIEWED')), 'verified_reviews_used': len(eligible_reviews), 'blocked_reviews_excluded': sum(r['review_reverification'] == 'BLOCKED' for r in signs), 'review_by_difficulty': comparison, 'review_feature_medians': medians}


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def run(pilot, labels, output, manifest=None, overlap_threshold=0.15, gap_threshold=0.15):
    require(not output.resolve().is_relative_to(pilot.resolve()), 'Output must be outside the frozen pilot directory')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    records, reviewed, expected, line_keys, provenance = load_inputs(pilot, labels, manifest)
    signs, lines = analyse(records, reviewed, expected, line_keys, overlap_threshold, gap_threshold)
    summary = {'version': VERSION, 'experiment': 'E05b', 'created_utc': datetime.now(timezone.utc).isoformat(), 'code_sha256': sha(Path(__file__).read_bytes()), 'input_hashes': provenance, 'coordinate_convention': CONVENTION, 'thresholds': {'intersection_over_smaller_complex': overlap_threshold, 'normalized_gap_moderate': gap_threshold}, **summarize(signs, lines), 'trainingDataApproved': False, 'databaseImportApproved': False, 'limitations': ['Frozen E05 integrity evidence only; original images and source annotation JSON not opened or reverified.', 'Same-source-line staged boxes only; excluded signs and adjacent lines are not included in pair metrics.', 'Overlap of rectangles is not evidence of pixel overlap or an incorrect annotation.', 'Difficulty thresholds are exploratory heuristics; line difficulty is the highest staged sign difficulty.', 'Page-balanced single-reviewer sample; descriptive comparisons only, no population estimates or causal inference.', 'Proposed lines are not training-ready: label accuracy, source completeness beyond manifest, rights and document-level split remain unverified.']}
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'sign_metrics.csv', signs)
    write_csv(output / 'line_metrics.csv', lines)
    write_csv(output / 'review_by_difficulty.csv', summary['review_by_difficulty'])
    write_csv(output / 'review_feature_medians.csv', summary['review_feature_medians'])
    summary['output_hashes'] = {p.name: sha(read_bytes(p)) for p in sorted(output.glob('*.csv'))}
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=EXPERIMENTS / 'e05-meh-v1.1')
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--manifest', type=Path, help='Override frozen manifest path; bytes must match')
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / 'e05b-spatial-complexity-v1')
    parser.add_argument('--overlap-threshold', type=float, default=0.15)
    parser.add_argument('--gap-threshold', type=float, default=0.15)
    args = parser.parse_args()
    labels = args.labels or args.pilot / 'e05-review-labels.json'
    summary = run(args.pilot, labels, args.output, args.manifest, args.overlap_threshold, args.gap_threshold)
    print(json.dumps(summary, indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
