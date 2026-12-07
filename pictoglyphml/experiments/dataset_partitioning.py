import argparse
import csv
import io
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import experiment_reporting as reporting

VERSION = '1.0.0'
EXPERIMENTS = curriculum.EXPERIMENTS
PARTITIONS = ('train', 'validation', 'test')
RATIOS = (0.70, 0.15, 0.15)
FEATURES = ('lines', 'signs', 'stage_1', 'stage_2', 'stage_3', 'stage_4')
E05C_FILES = ('line_difficulty_comparison.csv', 'method_comparison.csv', 'method_transitions.csv', 'proportional_sensitivity.csv', 'report.html', 'review_by_line_difficulty.csv')
LIMITATIONS = ['Provisional split by exact source image SHA-256 only; document, artefact, near-duplicate and cross-source grouping remain unresolved.', 'No source images, annotation JSON, licensing or label accuracy reverified.', 'All held lines stay excluded. Proposed lines and partitions are not approved training data.', 'Difficulty is a heuristic based on source bounding rectangles, not validated pixel complexity.', 'Eligibility and difficulty use frozen E05b/E05c data; review outcomes are not used to optimise split balance.', 'Do not train or evaluate on these partitions until a separate eligibility and document-group audit is complete. Freeze the final split before training or model selection.']
require = curriculum.require
sha = curriculum.sha
read_bytes = curriculum.read_bytes


def stage(row):
    require(row['maximum'] in curriculum.STRATA and row['proportional'] in curriculum.STRATA, 'Unknown difficulty')
    if row['maximum'] == 'EASY':
        require(row['proportional'] == 'EASY', 'Inconsistent easy line')
        return 1
    return {'EASY': 2, 'MODERATE': 3, 'COMPLEX': 4}[row['proportional']]


def read_inputs(e05b, e05c):
    previous, lines, signs, upstream = curriculum.load_inputs(e05b)
    summary_raw = read_bytes(e05c / 'summary.json')
    summary = json.loads(summary_raw)
    require(summary['experiment'] == 'E05c' and summary['version'] == '1.0.0', 'Unsupported E05c summary')
    require(summary['input_hashes'] == upstream and summary['upstream_input_hashes'] == previous['input_hashes'], 'E05b/E05c input identity mismatch')
    require(summary['trainingDataApproved'] is False and summary['databaseImportApproved'] is False, 'Unexpected approval state')
    raw = {name: read_bytes(e05c / name) for name in E05C_FILES}
    hashes = {name: sha(data) for name, data in raw.items()}
    require(hashes == summary['output_hashes'], 'E05c output checksum mismatch')
    detail = curriculum.indexed(raw['line_difficulty_comparison.csv'], 'line_id')
    expected, _, _, _, _ = curriculum.analyse(lines, signs)
    require(set(detail) == set(lines), 'Line membership mismatch')
    for row in expected:
        actual = detail[row['line_id']]
        for key in ('image_sha256', 'record_index', 'line_index', 'source_signs', 'staged_signs', 'excluded_signs', 'curriculum_status', *curriculum.METHODS, 'trainingDataApproved', 'databaseImportApproved'):
            require(actual[key] == str(row[key]), f'E05c line {key} mismatch')
    proposed = [row for row in detail.values() if row['curriculum_status'] == curriculum.PROPOSED]
    require(len(detail) == summary['source_lines'] and len(proposed) == summary['proposed_lines'] and len(detail)-len(proposed) == summary['held_lines'], 'E05c line count mismatch')
    require(sum(int(r['staged_signs']) for r in proposed) == summary['proposed_signs'] and previous['staged_signs'] == summary['staged_signs'], 'E05c sign count mismatch')
    for method in curriculum.METHODS:
        require({k: sum(r[method] == k for r in proposed) for k in curriculum.STRATA} == summary['method_line_counts'][method], 'E05c method count mismatch')
    for row in proposed:
        require(re.fullmatch(r'[0-9a-f]{64}', row['image_sha256']) is not None, 'Invalid candidate image hash')
        require(int(row['staged_signs']) > 0 and int(row['excluded_signs']) == 0, 'Incomplete candidate line')
    return detail, proposed, {'e05b': upstream, 'e05c_summary_sha256': sha(summary_raw), 'e05c_outputs': hashes, 'upstream': previous['input_hashes']}


def feature_vector(rows):
    counts = Counter(stage(row) for row in rows)
    return (len(rows), sum(int(row['staged_signs']) for row in rows), *(counts[i] for i in range(1, 5)))


def group_counts(n):
    require(n >= 3, 'Need at least three distinct candidate image hashes')
    validation = max(1, round(n * RATIOS[1]))
    test = max(1, round(n * RATIOS[2]))
    return n-validation-test, validation, test


def balance_score(vectors, totals):
    return sum(((value / total) - ratio) ** 2 for vector, ratio in zip(vectors, RATIOS) for value, total in zip(vector, totals) if total)


def plan(proposed, seed=17, trials=1024):
    require(1 <= trials <= 10000, 'Trials must be 1–10000')
    groups = defaultdict(list)
    for row in proposed:
        groups[row['image_sha256']].append(row)
    keys = sorted(groups)
    sizes = group_counts(len(keys))
    vectors = {key: feature_vector(groups[key]) for key in keys}
    totals = feature_vector(proposed)
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        order = keys.copy()
        rng.shuffle(order)
        sections = (order[:sizes[0]], order[sizes[0]:sizes[0]+sizes[1]], order[sizes[0]+sizes[1]:])
        sums = [tuple(sum(vectors[key][i] for key in section) for i in range(len(FEATURES))) for section in sections]
        missing = sum(value == 0 for values in sums for value, total in zip(values[2:], totals[2:]) if total)
        objective = (missing, balance_score(sums, totals))
        if best is None or objective < best[0]:
            best = (objective, sections, sums)
    objective, sections, sums = best
    assignment = {key: name for name, section in zip(PARTITIONS, sections) for key in section}
    metrics = [{'partition': name, 'image_hashes': len(section), **dict(zip(FEATURES, values))} for name, section, values in zip(PARTITIONS, sections, sums)]
    return assignment, metrics, {'empty_stage_partition_cells': objective[0], 'balance_score': objective[1]}


def build_rows(detail, assignment):
    rows = []
    for key, row in sorted(detail.items()):
        proposed = row['curriculum_status'] == curriculum.PROPOSED
        partition = assignment[row['image_sha256']] if proposed else 'HOLD'
        rows.append({'line_id': key, 'image_sha256': row['image_sha256'], 'record_index': row['record_index'], 'line_index': row['line_index'], 'staged_signs': row['staged_signs'], 'curriculum_status': row['curriculum_status'], 'partition': partition, 'difficulty_stage': stage(row) if proposed else '', 'training_introduction_stage': stage(row) if partition == 'train' else '', 'trainingDataApproved': False, 'databaseImportApproved': False})
    return rows


def render(summary, metrics):
    sections = [reporting.section('Planning only', reporting.paragraph('Exact-image-hash partition proposal. Training is blocked pending document grouping, rights and annotation checks.')), reporting.section('Partition balance', reporting.table(('Partition', 'Image hashes', 'Lines', 'Signs', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4'), ((r['partition'], r['image_hashes'], *(r[f] for f in FEATURES)) for r in metrics))), reporting.section('Difficulty composition', reporting.stacked_bars([(r['partition'], {'EASY': r['stage_1']+r['stage_2'], 'MODERATE': r['stage_3'], 'COMPLEX': r['stage_4']}) for r in metrics], curriculum.STRATA)), reporting.section('Cumulative training stages', reporting.table(('Stage', 'Cumulative candidate lines'), enumerate(summary['cumulative_training_lines'], 1))), reporting.section('Limitations', ''.join(reporting.paragraph(x) for x in LIMITATIONS))]
    return reporting.document('Dataset partition planning', 'E06a / provisional exact-image grouping', sections)


def run(e05b, e05c, output, seed=17, trials=1024):
    require(not any(output.resolve().is_relative_to(p.resolve()) for p in (e05b, e05c)), 'Output must be outside frozen input directories')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    detail, proposed, hashes = read_inputs(e05b, e05c)
    assignment, metrics, objective = plan(proposed, seed, trials)
    rows = build_rows(detail, assignment)
    train = metrics[0]
    summary = {'version': VERSION, 'experiment': 'E06a', 'created_utc': datetime.now(timezone.utc).isoformat(), 'input_hashes': hashes, 'code_hashes': {p.name: sha(p.read_bytes()) for p in (Path(__file__), Path(curriculum.__file__), Path(reporting.__file__))}, 'seed': seed, 'trials': trials, 'target_ratios': dict(zip(PARTITIONS, RATIOS)), 'grouping': 'EXACT_IMAGE_SHA256_ONLY', 'objective': objective, 'source_lines': len(detail), 'proposed_lines': len(proposed), 'held_lines': len(detail)-len(proposed), 'partitions': metrics, 'cumulative_training_lines': [sum(train[f'stage_{i}'] for i in range(1, j+1)) for j in range(1, 5)], 'trainingDataApproved': False, 'databaseImportApproved': False, 'partition_status': 'PROVISIONAL_NOT_APPROVED', 'limitations': LIMITATIONS}
    output.mkdir(parents=True, exist_ok=False)
    curriculum.write_csv(output / 'line_partition_plan.csv', rows)
    curriculum.write_csv(output / 'partition_summary.csv', metrics)
    reporting.write_report(output / 'report.html', render(summary, metrics))
    summary['output_hashes'] = {p.name: sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Plan provisional image-grouped curriculum partitions')
    parser.add_argument('--spatial', type=Path, default=EXPERIMENTS / 'e05b-spatial-complexity-v1')
    parser.add_argument('--curriculum', type=Path, default=EXPERIMENTS / 'e05c-curriculum-difficulty-v1')
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / 'e06a-dataset-partitioning-v1')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--trials', type=int, default=1024)
    args = parser.parse_args()
    print(json.dumps(run(args.spatial, args.curriculum, args.output, args.seed, args.trials), indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
