"""Measure how source-provided sign labels are represented in provisional datasets."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_partitioning as partitioning
from pictoglyphml.experiments import experiment_reporting as reporting

EXPERIMENTS = curriculum.EXPERIMENTS
SCOPES = ('all', 'proposed', 'held', 'train', 'validation', 'test')
PARTITIONS = partitioning.PARTITIONS
VERSION = '1.0.0'
RARE_MAX = 5
LIMITATIONS = [
    'Gardiner strings are exact source assertions, not independently verified sign identities. No alias merging or Unicode normalisation is applied.',
    'Only staged MEH signs are counted; excluded source annotations are not represented in the class counts.',
    'Image hashes are exact image groups, not documents or artefacts. Different hashes may still depict related material.',
    'Partition comparisons are descriptive audits of a provisional split, not model evaluation or permission to tune on a final test set.',
    'Rare means one to five staged occurrences in the stated scope. This is an exploratory reporting convention, not a training threshold.',
    'Human review assessed geometry, not sign identity. No image pixels, live annotations or licence terms are reverified.',
    'No resampling, label correction, data approval or partition modification is performed.'
]
require = curriculum.require
sha = curriculum.sha
read_bytes = curriculum.read_bytes


def read_stage(pilot, upstream):
    """Read the original staged labels and check their recorded identity."""
    raw = read_bytes(pilot / 'summary.json')
    summary = json.loads(raw)
    require(sha(raw) == upstream['pilot_summary_sha256'], 'E05 summary checksum mismatch')
    require(summary['version'] == '1.1.0', 'Unsupported E05 version')
    require(summary['trainingDataApproved'] is False and summary['databaseImportApproved'] is False, 'Unexpected E05 approval')
    for key in ('stage_sha256', 'manifest_sha256', 'packet_sha256'):
        require(summary[key] == upstream[key], f'E05 {key} mismatch')
    require(summary['code_sha256'] == upstream['pilot_code_sha256'], 'E05 code identity mismatch')
    with (pilot / 'staged_annotations.jsonl').open('rb') as stream:
        stage = stream.read(128 * 1024**2 + 1)
    require(len(stage) <= 128 * 1024**2, 'Stage exceeds 128 MiB limit')
    require(sha(stage) == upstream['stage_sha256'], 'Staged annotation checksum mismatch')
    records = {}
    for entry in stage.splitlines():
        record = json.loads(entry)
        key = record['annotation_id']
        require(key and key not in records, 'Missing or duplicate staged annotation ID')
        records[key] = record
    require(len(records) == summary['eligible_signs'], 'Staged annotation count mismatch')
    return records


def read_partitions(path, lines, groups, spatial_hashes, upstream):
    """Check the frozen plan without changing its assignments."""
    raw = read_bytes(path / 'summary.json')
    summary = json.loads(raw)
    require(summary['experiment'] == 'E06a' and summary['version'] == '1.0.0', 'Unsupported partition summary')
    require(summary['partition_status'] == 'PROVISIONAL_NOT_APPROVED' and summary['grouping'] == 'EXACT_IMAGE_SHA256_ONLY', 'Unexpected partition status')
    require(summary['trainingDataApproved'] is False and summary['databaseImportApproved'] is False, 'Unexpected partition approval')
    require(summary['input_hashes']['e05b'] == spatial_hashes and summary['input_hashes']['upstream'] == upstream, 'Partition/spatial provenance mismatch')
    names = ('line_partition_plan.csv', 'partition_summary.csv', 'report.html')
    files = {name: read_bytes(path / name) for name in names}
    require({name: sha(data) for name, data in files.items()} == summary['output_hashes'], 'Partition output checksum mismatch')
    plan = curriculum.indexed(files[names[0]], 'line_id')
    require(set(plan) == set(lines), 'Partition line membership mismatch')
    assignment = {}
    metrics = {name: Counter() for name in PARTITIONS}
    images = defaultdict(set)
    for key, row in plan.items():
        line = lines[key]
        require(all(row[field] == line[field] for field in ('image_sha256', 'record_index', 'line_index', 'staged_signs', 'curriculum_status')), 'Partition line reference mismatch')
        require(row['trainingDataApproved'] == row['databaseImportApproved'] == 'False', 'Unexpected line approval')
        name = row['partition']
        if line['curriculum_status'] != curriculum.PROPOSED:
            require(name == 'HOLD' and not row['difficulty_stage'] and not row['training_introduction_stage'], 'Held line cannot enter partition')
            continue
        require(name in PARTITIONS, 'Candidate line has invalid partition')
        image = row['image_sha256']
        require(image and assignment.setdefault(image, name) == name, 'Image crosses partitions')
        stage = partitioning.stage(curriculum.measures(line, groups[key]))
        require(row['difficulty_stage'] == str(stage) and row['training_introduction_stage'] == (str(stage) if name == 'train' else ''), 'Curriculum stage mismatch')
        images[name].add(image)
        metrics[name].update({'lines': 1, 'signs': int(line['staged_signs']), f'stage_{stage}': 1})
    expected = [{'partition': name, 'image_hashes': len(images[name]), **{field: metrics[name][field] for field in partitioning.FEATURES}} for name in PARTITIONS]
    require(summary['partitions'] == expected and all(row['lines'] > 0 for row in expected), 'Partition summary counts mismatch')
    require(summary['source_lines'] == len(lines) and summary['proposed_lines'] == sum(r['lines'] for r in expected) and summary['held_lines'] == sum(r['partition'] == 'HOLD' for r in plan.values()), 'Partition totals mismatch')
    return plan, {'partition_summary_sha256': sha(raw), 'partition_outputs': summary['output_hashes']}


def join_records(records, lines, groups, plan, upstream):
    """Match labels to geometry using annotation IDs and source coordinates."""
    expected = {s['annotation_id']: s for group in groups.values() for s in group}
    require(set(records) == set(expected), 'Staged/spatial annotation membership mismatch')
    seen = set()
    for identity, record in sorted(records.items()):
        sign = expected[identity]
        line = lines[sign['line_id']]
        source = record['source']
        key = (source['sha256'], source['record_index'], source['line_index'], source['sign_index'])
        require(all(type(i) is int and i >= 0 for i in key[1:]), 'Invalid source index')
        require(key not in seen, 'Duplicate staged source coordinate')
        seen.add(key)
        require(key == (line['annotation_sha256'], int(line['record_index']), int(line['line_index']), int(sign['sign_index'])), 'Staged/spatial source coordinate mismatch')
        require(record['image']['sha256'] == sign['image_sha256'] and source['manifest_sha256'] == upstream['manifest_sha256'], 'Staged image or manifest mismatch')
        require(record['dataset'] == 'MEH' and record['source_label_status'] == 'SOURCE_PROVIDED_UNVERIFIED', 'Unexpected source label status')
        require(record['trainingDataApproved'] is False and record['databaseImportApproved'] is False, 'Unexpected staged approval')
        label = source['gardiner']
        require(isinstance(label, str) and bool(label.strip()) and source['source_label'] == 'Hieroglyph' and source['raw_annotation']['label'] == 'Hieroglyph' and source['raw_annotation']['text'] == label, 'Missing or inconsistent source label')
        yield label, sign['image_sha256'], sign['line_id'], plan[sign['line_id']]['partition']


def analyse(rows):
    """Count classes and page coverage without interpreting sign identities."""
    counts = {scope: Counter() for scope in SCOPES}
    images = {scope: defaultdict(Counter) for scope in SCOPES}
    lines = {scope: defaultdict(set) for scope in SCOPES}
    for label, image, line, partition in rows:
        scopes = ('all', 'held') if partition == 'HOLD' else ('all', 'proposed', partition)
        for scope in scopes:
            counts[scope][label] += 1
            images[scope][label][image] += 1
            lines[scope][label].add(line)
    frequencies, metrics = [], []
    for scope in SCOPES:
        counter = counts[scope]
        total = sum(counter.values())
        ranked = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        cumulative = 0
        for rank, (label, count) in enumerate(ranked, 1):
            cumulative += count
            pages = images[scope][label]
            frequencies.append({'scope': scope, 'rank': rank, 'source_gardiner': label, 'count': count, 'share': count / total, 'cumulative_share': cumulative / total, 'image_hashes': len(pages), 'lines': len(lines[scope][label]), 'largest_image_share': max(pages.values()) / count})
        metrics.append({'scope': scope, 'signs': total, 'classes': len(counter), 'singletons': sum(v == 1 for v in counter.values()), 'rare_classes_1_to_5': sum(1 <= v <= RARE_MAX for v in counter.values()), 'single_image_classes': sum(len(v) == 1 for v in images[scope].values()), 'largest_class_share': ranked[0][1] / total if total else None, 'top_ten_share': sum(v for _, v in ranked[:10]) / total if total else None, 'max_min_ratio': ranked[0][1] / ranked[-1][1] if total else None, 'effective_classes': total**2 / sum(v*v for v in counter.values()) if total else None})
    coverage = []
    for label in sorted(counts['all']):
        row = {'source_gardiner': label, **{scope: counts[scope][label] for scope in SCOPES}}
        row.update(proposed_image_hashes=len(images['proposed'][label]), train_image_hashes=len(images['train'][label]), retention=row['proposed']/row['all'], validation_absent_from_train=bool(row['validation'] and not row['train']), test_absent_from_train=bool(row['test'] and not row['train']))
        coverage.append(row)
    return frequencies, metrics, coverage


def render(metrics, frequencies, coverage):
    """Present the audit as an offline, readable HTML report."""
    headers = ('Scope', 'Signs', 'Classes', 'Singletons', 'Rare (1–5)', 'Single-image classes', 'Effective classes', 'Top ten share')
    overview = reporting.table(headers, ((r['scope'], r['signs'], r['classes'], r['singletons'], r['rare_classes_1_to_5'], r['single_image_classes'], f"{r['effective_classes']:.2f}" if r['effective_classes'] is not None else 'N/A', f"{r['top_ten_share']:.1%}" if r['top_ten_share'] is not None else 'N/A') for r in metrics))
    sections = [reporting.section('Class balance', reporting.paragraph('All labels are source assertions. Counts are occurrence counts, not independent observations.') + overview)]
    for scope in ('all', 'proposed', 'train'):
        top = [r for r in frequencies if r['scope'] == scope][:20]
        peak = max((r['count'] for r in top), default=1)
        bars = ''.join(f'<div class="bar-row"><strong>{reporting.text(r["source_gardiner"])}</strong><div class="bar" role="img" aria-label="{r["count"]} occurrences"><span style="width:{100*r["count"]/peak:.6f}%;background:#347a62"></span></div><small>{r["count"]} occurrences · {r["share"]:.2%} · {r["image_hashes"]} image hashes · cumulative {r["cumulative_share"]:.2%}</small></div>' for r in top)
        sections.append(reporting.section(f'{scope.title()} — twenty most frequent labels', bars or reporting.paragraph('No labels.')))
    gaps = [r for r in coverage if r['validation_absent_from_train'] or r['test_absent_from_train']]
    columns = ('source_gardiner', *SCOPES, 'proposed_image_hashes', 'train_image_hashes')
    sections.append(reporting.section('Labels absent from training', reporting.paragraph(f'{len(gaps)} distinct labels appear in validation or test but not training. This is a descriptive warning, not a recommendation to change the final test set.') + reporting.table(columns, ([r[k] for k in columns] for r in gaps))))
    sections.append(reporting.section('Complete class coverage', '<details><summary>Show all source labels</summary>' + reporting.table(columns, ([r[k] for k in columns] for r in coverage)) + '</details>'))
    sections.append(reporting.section('Limitations', ''.join(reporting.paragraph(value) for value in LIMITATIONS)))
    return reporting.document('MEH sign-class balance', 'Descriptive audit of source labels — no training approval', sections)


def run(pilot, spatial, partitions, output):
    """Verify the inputs, join the records and write a new report directory."""
    require(not any(output.resolve().is_relative_to(p.resolve()) for p in (pilot, spatial, partitions)), 'Output must be outside frozen input directories')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    previous, lines, groups, hashes = curriculum.load_inputs(spatial)
    upstream = previous['input_hashes']
    records = read_stage(pilot, upstream)
    plan, partition_hashes = read_partitions(partitions, lines, groups, hashes, upstream)
    frequencies, metrics, coverage = analyse(join_records(records, lines, groups, plan, upstream))
    require(metrics[0]['signs'] == previous['staged_signs'], 'Joined count mismatch')
    require(metrics[1]['signs'] + metrics[2]['signs'] == metrics[0]['signs'] and sum(r['signs'] for r in metrics[3:]) == metrics[1]['signs'], 'Scope count mismatch')
    summary = {'version': VERSION, 'experiment': 'MEH_DATASET_BALANCE', 'created_utc': datetime.now(timezone.utc).isoformat(), 'input_hashes': {'spatial': hashes, 'upstream': upstream, **partition_hashes}, 'code_hashes': {p.name: sha(p.read_bytes()) for p in (Path(__file__), Path(curriculum.__file__), Path(partitioning.__file__), Path(reporting.__file__))}, 'label_status': 'SOURCE_PROVIDED_UNVERIFIED', 'rare_max': RARE_MAX, 'scope_metrics': metrics, 'classes_absent_from_train': {scope: sum(r[f'{scope}_absent_from_train'] for r in coverage) for scope in ('validation', 'test')}, 'occurrences_absent_from_train': {scope: sum(r[scope] for r in coverage if r[f'{scope}_absent_from_train']) for scope in ('validation', 'test')}, 'classes_excluded_entirely_from_proposed': sum(not r['proposed'] for r in coverage), 'trainingDataApproved': False, 'databaseImportApproved': False, 'limitations': LIMITATIONS}
    output.mkdir(parents=True, exist_ok=False)
    curriculum.write_csv(output / 'class_frequency.csv', frequencies)
    curriculum.write_csv(output / 'scope_summary.csv', metrics)
    curriculum.write_csv(output / 'class_partition_coverage.csv', coverage)
    reporting.write_report(output / 'report.html', render(metrics, frequencies, coverage))
    summary['output_hashes'] = {path.name: sha(path.read_bytes()) for path in sorted(output.iterdir()) if path.is_file()}
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    """Run the balance audit from the command line or experiment queue."""
    parser = argparse.ArgumentParser(description='Audit source-provided MEH sign-class balance')
    parser.add_argument('--pilot', type=Path, default=EXPERIMENTS / 'e05-meh-v1.1')
    parser.add_argument('--spatial', type=Path, default=EXPERIMENTS / 'e05b-spatial-complexity-v1')
    parser.add_argument('--partitions', type=Path, default=EXPERIMENTS / 'e06a-dataset-partitioning-v1')
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / 'meh-dataset-balance-v1')
    args = parser.parse_args()
    print(json.dumps(run(args.pilot, args.spatial, args.partitions, args.output), indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
