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

from pictoglyphml.experiments import experiment_reporting as reporting


VERSION = '1.0.0'
EXPERIMENTS = Path('/mnt/e/ml/experiments/pictoglyph')
STRATA = ('EASY', 'MODERATE', 'COMPLEX')
PROPOSED = 'PROPOSED_NOT_APPROVED'
FILES = ('sign_metrics.csv', 'line_metrics.csv', 'review_by_difficulty.csv', 'review_feature_medians.csv')
RULES = {'maximum': 'Maximum ordinal sign score (0/1/2).', 'mean': 'Mean ordinal score: easy <= 0.5; complex >= 1.5.', 'proportional': 'Complex fraction: easy <= 0.05; complex >= 0.30. Easy need not mean separated signs.', 'percentile_80': 'Nearest-rank 80th percentile of ordinal sign scores.', 'percentile_90': 'Nearest-rank 90th percentile of ordinal sign scores.', 'composite': 'Equal mean of overlap, proximity, density and scale components; easy <= 1/3; complex >= 2/3.'}
METHODS = tuple(RULES)
LIMITATIONS = ['Fixed exploratory rules, not validated measures of true difficulty.', 'Existing holds remain unchanged. Proposed lines are not training-ready.', 'Unreviewed signs are not assumed correct. Bounding box overlap is not pixel overlap.', 'Review comparisons are descriptive, page-balanced and single-reviewer; no threshold selected using reviews.', 'Composite weights and thresholds are illustrative; summed box area is not union area.', 'Only frozen E05b outputs checked; live images, source annotations and manifests were not reverified.', 'No dataset split or training approval; rights and document-level grouping remain unresolved.']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bytes(path):
    with path.open('rb') as stream:
        data = stream.read(64 * 1024**2 + 1)
    require(len(data) <= 64 * 1024**2, f'Input exceeds 64 MiB: {path.name}')
    return data


def indexed(data, key):
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    result = {}
    for row in reader:
        require(None not in row and all(v is not None for v in row.values()), 'Malformed CSV row')
        require(row[key] and row[key] not in result, f'Missing or duplicate {key}')
        result[row[key]] = row
    return result


def number(value, maximum=math.inf):
    result = float(value)
    require(math.isfinite(result) and 0 <= result <= maximum, f'Invalid number: {value}')
    return result


def band(score, low, high):
    return 'EASY' if score <= low else 'COMPLEX' if score >= high else 'MODERATE'


def nearest_rank(scores, quantile):
    require(bool(scores) and 0 < quantile <= 1, 'Invalid percentile input')
    return sorted(scores)[math.ceil(quantile * len(scores)) - 1]


def load_inputs(source):
    summary_raw = read_bytes(source / 'summary.json')
    summary = json.loads(summary_raw)
    require(summary['experiment'] == 'E05b' and summary['version'] == '1.0.0', 'Unsupported input version')
    require(summary['trainingDataApproved'] is False and summary['databaseImportApproved'] is False, 'Unexpected approval state')
    raw = {name: read_bytes(source / name) for name in FILES}
    hashes = {name: sha(data) for name, data in raw.items()}
    require(hashes == summary['output_hashes'], 'E05b output checksum mismatch')
    signs = indexed(raw['sign_metrics.csv'], 'annotation_id')
    lines = indexed(raw['line_metrics.csv'], 'line_id')
    require(len(signs) == summary['staged_signs'] and len(lines) == summary['source_lines'], 'Input count mismatch')
    groups = defaultdict(list)
    for sign in signs.values():
        require(sign['line_id'] in lines and sign['difficulty'] in STRATA, 'Invalid sign membership or difficulty')
        require(sign['review_decision'] in {'ACCEPT', 'REJECT', 'UNCERTAIN', 'UNREVIEWED'}, 'Invalid decision')
        require(sign['review_reverification'] in {'VERIFIED_BYTES', 'BLOCKED', 'NOT_REVERIFIED'}, 'Invalid review integrity state')
        require((sign['review_decision'] == 'UNREVIEWED') == (sign['review_reverification'] == 'NOT_REVERIFIED'), 'Review state mismatch')
        number(sign['max_intersection_over_smaller'], 1)
        number(sign['outside_parent_fraction'], 1)
        require(number(sign['relative_area']) > 0, 'Relative area must be positive')
        if sign['nearest_gap_normalized']:
            number(sign['nearest_gap_normalized'])
        groups[sign['line_id']].append(sign)
    require(dict(Counter(r['difficulty'] for r in signs.values())) == summary['sign_difficulty'], 'Sign counts mismatch')
    require(dict(Counter(r['difficulty'] for r in lines.values())) == summary['line_difficulty'], 'Line counts mismatch')
    require(dict(Counter(r['curriculum_status'] for r in lines.values())) == summary['curriculum_status'], 'Status counts mismatch')
    require(dict(Counter(s['review_decision'] for s in signs.values() if s['review_decision'] != 'UNREVIEWED')) == summary['review_decisions'], 'Review count mismatch')
    require(sum(s['review_reverification'] == 'VERIFIED_BYTES' for s in signs.values()) == summary['verified_reviews_used'], 'Verified review count mismatch')
    require(sum(s['review_reverification'] == 'BLOCKED' for s in signs.values()) == summary['blocked_reviews_excluded'], 'Blocked review count mismatch')
    for key, line in lines.items():
        group = groups[key]
        staged, excluded, total = map(int, (line['staged_signs'], line['excluded_signs'], line['source_signs']))
        require(staged == len(group) and excluded >= 0 and total == staged + excluded, 'Line count mismatch')
        require(all(s['image_sha256'] == line['image_sha256'] and int(s['line_signs']) == staged and int(s['line_excluded_signs']) == excluded for s in group), 'Line/sign reference mismatch')
        require(len({int(s['sign_index']) for s in group}) == staged, 'Duplicate sign index')
        require(line['difficulty'] == (STRATA[max(STRATA.index(s['difficulty']) for s in group)] if group else 'NOT_ASSESSED'), 'Maximum difficulty mismatch')
        if group:
            number(line['box_area_sum_over_line_area'])
            require(all(bool(s['nearest_gap_normalized']) == (staged > 1) for s in group), 'Unexpected neighbour distance')
            counts = Counter(s['review_decision'] for s in group)
            require(all(int(line[f]) == counts[d] for f, d in zip(('accepted','rejected','uncertain','unreviewed'), ('ACCEPT','REJECT','UNCERTAIN','UNREVIEWED'))), 'Line review count mismatch')
        expected = 'HOLD_NO_ELIGIBLE_SIGNS' if not group else 'HOLD_INCOMPLETE_SOURCE_LINE' if excluded else 'HOLD_BLOCKED_REVIEW' if any(s['review_reverification'] == 'BLOCKED' for s in group) else 'HOLD_GEOMETRY_REVIEW' if any(s['review_decision'] in {'REJECT','UNCERTAIN'} for s in group) else 'HOLD_PARENT_BOUNDARY_REVIEW' if any(float(s['outside_parent_fraction']) > 0 for s in group) else PROPOSED
        require(line['curriculum_status'] == expected, 'Eligibility mismatch')
    require(sum(int(r['excluded_signs']) for r in lines.values()) == summary['excluded_source_signs'], 'Excluded count mismatch')
    require(dict(Counter(r['difficulty'] for r in lines.values() if r['curriculum_status'] == PROPOSED)) == summary['proposed_lines_by_difficulty'], 'Proposed count mismatch')
    return summary, lines, groups, {'e05b_summary_sha256': sha(summary_raw), **hashes}


def measures(line, group):
    scores = [STRATA.index(s['difficulty']) for s in group]
    mean = statistics.fmean(scores)
    fraction = scores.count(2) / len(scores)
    overlap = statistics.fmean(float(s['max_intersection_over_smaller']) for s in group)
    proximity = statistics.fmean(max(0.0, 1-float(s['nearest_gap_normalized'])/0.15) if s['nearest_gap_normalized'] else 0.0 for s in group)
    density = min(1.0, float(line['box_area_sum_over_line_area']))
    scale = statistics.fmean(min(1.0, abs(math.log2(float(s['relative_area'])))/2) for s in group)
    composite = statistics.fmean((overlap, proximity, density, scale))
    return {'easy_signs': scores.count(0), 'moderate_signs': scores.count(1), 'complex_signs': scores.count(2), 'mean_ordinal': mean, 'complex_fraction': fraction, 'overlap_component': overlap, 'proximity_component': proximity, 'density_component': density, 'scale_component': scale, 'composite_score': composite, 'maximum': STRATA[max(scores)], 'mean': band(mean, .5, 1.5), 'proportional': band(fraction, .05, .30), 'percentile_80': STRATA[nearest_rank(scores, .8)], 'percentile_90': STRATA[nearest_rank(scores, .9)], 'composite': band(composite, 1/3, 2/3)}


def analyse(lines, groups):
    detail, comparisons, reviews, transitions = [], [], [], []
    assessed = {key: measures(line, groups[key]) for key, line in lines.items() if groups[key]}
    for key, line in sorted(lines.items()):
        row = {k: line[k] for k in ('line_id', 'image_sha256', 'record_index', 'line_index', 'source_signs', 'staged_signs', 'excluded_signs', 'curriculum_status')}
        row.update(assessed.get(key, {}))
        if line['curriculum_status'] != PROPOSED:
            row.update({m: 'HOLD' for m in METHODS})
        row.update(trainingDataApproved=False, databaseImportApproved=False)
        detail.append(row)
    candidates = [r for r in detail if r['curriculum_status'] == PROPOSED]
    require(bool(candidates), 'No proposed lines')
    for method in METHODS:
        for difficulty in STRATA:
            selected = [r for r in candidates if r[method] == difficulty]
            pages = Counter(r['image_sha256'] for r in selected)
            comparisons.append({'method': method, 'difficulty': difficulty, 'lines': len(selected), 'signs': sum(int(r['staged_signs']) for r in selected), 'image_hashes': len(pages), 'largest_image_line_share': max(pages.values())/len(selected) if selected else None})
        for old in STRATA:
            for new in STRATA:
                transitions.append({'method': method, 'maximum': old, 'alternative': new, 'lines': sum(r['maximum'] == old and r[method] == new for r in candidates)})
        for scope in ('all_assessed', 'proposed_only'):
            buckets = defaultdict(Counter)
            for key, values in assessed.items():
                if scope == 'proposed_only' and lines[key]['curriculum_status'] != PROPOSED:
                    continue
                for sign in groups[key]:
                    if sign['review_reverification'] == 'VERIFIED_BYTES':
                        buckets[values[method]][sign['review_decision']] += 1
            for difficulty in STRATA:
                counts = buckets[difficulty]
                n = sum(counts.values())
                reviews.append({'method': method, 'scope': scope, 'line_difficulty': difficulty, 'reviewed_signs': n, 'accepted': counts['ACCEPT'], 'rejected': counts['REJECT'], 'uncertain': counts['UNCERTAIN'], 'accepted_fraction_all': counts['ACCEPT']/n if n else None})
    sensitivity = []
    for low in (0.0, .05, .10, .15):
        for high in (.20, .30, .40, .50):
            counts = Counter(band(r['complex_fraction'], low, high) for r in candidates)
            sensitivity.append({'easy_max': low, 'complex_min': high, **{k.lower(): counts[k] for k in STRATA}})
    return detail, comparisons, reviews, transitions, sensitivity


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def render_report(summary, comparisons, reviews, sensitivity):
    rows = [(m, {r['difficulty']: r['lines'] for r in comparisons if r['method'] == m}) for m in METHODS]
    sign_rows = [(m, {r['difficulty']: r['signs'] for r in comparisons if r['method'] == m}) for m in METHODS]
    sections = [reporting.section('Scope and safeguards', reporting.paragraph(f"{summary['proposed_lines']} proposed lines; {summary['held_lines']} held lines unchanged; {summary['proposed_signs']} staged signs in proposed lines. None approved for training or database import.")), reporting.section('Curriculum composition by line count', reporting.stacked_bars(rows, STRATA)), reporting.section('Curriculum composition by sign count', reporting.stacked_bars(sign_rows, STRATA, 'signs')), reporting.section('Method definitions', reporting.table(('Method', 'Fixed rule'), RULES.items()) + reporting.paragraph('Composite: mean maximum intersection over smaller box; mean proximity max(0, 1 - normalized gap / 0.15), singleton 0; clipped summed box area / line area; mean clipped absolute log2(relative area) / 2. Equal weights.')), reporting.section('Page coverage', reporting.table(('Method', 'Difficulty', 'Lines', 'Signs', 'Image hashes', 'Largest image share'), ((r['method'], r['difficulty'], r['lines'], r['signs'], r['image_hashes'], '—' if r['largest_image_line_share'] is None else f"{r['largest_image_line_share']:.1%}") for r in comparisons))), reporting.section('Proportional threshold sensitivity', reporting.table(('Easy maximum', 'Complex minimum', 'Easy', 'Moderate', 'Complex'), ((r['easy_max'], r['complex_min'], r['easy'], r['moderate'], r['complex']) for r in sensitivity))), reporting.section('Human reviews by line difficulty', reporting.paragraph('All assessed lines shown, including held lines. These are sign-level decisions grouped by line difficulty, not independent line-level labels. Proposed-only comparisons exclude known rejected and uncertain reviews by construction.') + reporting.table(('Method', 'Difficulty', 'Reviewed', 'Accepted', 'Rejected', 'Uncertain'), ((r['method'], r['line_difficulty'], r['reviewed_signs'], r['accepted'], r['rejected'], r['uncertain']) for r in reviews if r['scope'] == 'all_assessed'))), reporting.section('Limitations', ''.join(reporting.paragraph(v) for v in LIMITATIONS)), reporting.section('Provenance', reporting.table(('Input', 'SHA-256'), summary['input_hashes'].items()) + reporting.table(('Implementation', 'SHA-256'), summary['code_hashes'].items()))]
    return reporting.document('Curriculum difficulty sensitivity', 'E05c / exploratory comparison using frozen E05b outputs', sections)


def run(source, output):
    require(not output.resolve().is_relative_to(source.resolve()), 'Output must be outside frozen E05b directory')
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    previous, lines, groups, hashes = load_inputs(source)
    detail, comparisons, reviews, transitions, sensitivity = analyse(lines, groups)
    proposed = [r for r in detail if r['curriculum_status'] == PROPOSED]
    summary = {'version': VERSION, 'experiment': 'E05c', 'created_utc': datetime.now(timezone.utc).isoformat(), 'input_hashes': hashes, 'code_hashes': {p.name: sha(p.read_bytes()) for p in (Path(__file__), Path(reporting.__file__))}, 'upstream_input_hashes': previous['input_hashes'], 'source_lines': len(lines), 'staged_signs': previous['staged_signs'], 'proposed_lines': len(proposed), 'held_lines': len(lines)-len(proposed), 'proposed_signs': sum(int(r['staged_signs']) for r in proposed), 'methods': RULES, 'method_line_counts': {m: {r['difficulty']: r['lines'] for r in comparisons if r['method'] == m} for m in METHODS}, 'trainingDataApproved': False, 'databaseImportApproved': False, 'limitations': LIMITATIONS}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (('line_difficulty_comparison.csv', detail), ('method_comparison.csv', comparisons), ('review_by_line_difficulty.csv', reviews), ('method_transitions.csv', transitions), ('proportional_sensitivity.csv', sensitivity)):
        write_csv(output / name, rows)
    reporting.write_report(output / 'report.html', render_report(summary, comparisons, reviews, sensitivity))
    summary['output_hashes'] = {p.name: sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()}
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Compare curriculum difficulty measures using frozen E05b results')
    parser.add_argument('--input', type=Path, default=EXPERIMENTS / 'e05b-spatial-complexity-v1')
    parser.add_argument('--output', type=Path, default=EXPERIMENTS / 'e05c-curriculum-difficulty-v1')
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output), indent=2), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
