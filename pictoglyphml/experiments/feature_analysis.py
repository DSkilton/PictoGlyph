"""Explore relationships and redundancy in numerical geometry features."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_balance_analysis as balance
from pictoglyphml.experiments import experiment_reporting as reporting
from pictoglyphml.experiments import dataset_profiler as profiler

VERSION = '1.0.0'
FIELDS = {'sign': profiler.SIGN_FIELDS, 'line': profiler.LINE_FIELDS}
VIF_FIELDS = {'sign': ('line_signs', 'max_iou', 'max_intersection_over_smaller', 'overlapping_neighbours', 'nearest_gap_px', 'nearest_gap_normalized', 'relative_area'), 'line': ('staged_signs', 'overlapping_pairs', 'overlap_pair_fraction', 'box_area_sum_over_line_area', 'signs_per_megapixel', 'max_iou', 'max_intersection_over_smaller', 'min_normalized_gap')}
LIMITATIONS = [
    'All-data correlations describe the frozen geometry only. Training-only correlations and VIF are exploratory; the split is provisional and not approved.',
    'Pairwise correlations use available pairs; VIF uses common complete rows. Missing values are not replaced with zero. Constant columns have undefined correlations.',
    'Spearman uses average ranks for ties. No significance tests are reported because signs and lines within images are not independent.',
    'VIF is calculated for a predeclared numerical feature set, not all metadata or embeddings. Constant columns are excluded; near-exact linear dependencies are reported separately.',
    'The line feature set omits source_signs and excluded_signs because source_signs = staged_signs + excluded_signs. Sign exclusions and parent-boundary fractions are omitted from VIF as eligibility-related fields.',
    'Geometry may be related by construction. High correlation or VIF does not justify automatic feature removal, establish causality, or measure neural network performance.',
    'Only frozen E05b and E06a outputs are checked. No images, labels, licences, document grouping or training eligibility are reverified.'
]


def matrix(rows, fields):
    """Read numerical features, keeping missing values distinct from zero."""
    values = np.array([[float(row[field]) if row[field] != '' else np.nan for field in fields] for row in rows], dtype=np.float64).reshape(len(rows), len(fields))
    if np.isinf(values).any() or any(row[field] != '' and not np.isfinite(float(row[field])) for row in rows for field in fields):
        raise ValueError('Non-finite input feature')
    return values


def average_ranks(values):
    """Assign tied observations the average of their sorted ranks."""
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1, len(values)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:stop]] = (start + stop + 1) / 2
    return ranks


def correlation(x, y, method):
    """Calculate a correlation from finite paired observations."""
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3:
        return n, None, 'INSUFFICIENT_PAIRS'
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return n, None, 'CONSTANT_FEATURE'
    if method == 'spearman':
        x, y = average_ranks(x), average_ranks(y)
    elif method != 'pearson':
        raise ValueError('Unknown correlation method')
    x, y = x - x.mean(), y - y.mean()
    value = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
    return n, float(np.clip(value, -1, 1)), 'OK'


def correlations(values, fields, scope, level):
    """Return full symmetric matrices with the count behind each cell."""
    result = []
    for method in ('pearson', 'spearman'):
        for i, x in enumerate(fields):
            for j in range(i, len(fields)):
                y = fields[j]
                n, value, status = correlation(values[:, i], values[:, j], method)
                row = dict(scope=scope, level=level, method=method, feature_x=x, feature_y=y, paired_rows=n, missing_pairs=len(values)-n, correlation=value, status=status)
                result.append(row)
                if i != j:
                    result.append(dict(row, feature_x=y, feature_y=x))
    return result


def variance_inflation(values, fields, level):
    """Measure linear redundancy using common complete training rows."""
    complete = values[np.isfinite(values).all(axis=1)]
    n = len(complete)
    active = [i for i in range(len(fields)) if n and np.ptp(complete[:, i]) > 0]
    p = len(active)
    standard = (complete[:, active] - complete[:, active].mean(axis=0)) / complete[:, active].std(axis=0) if p else np.empty((n, 0))
    rank = int(np.linalg.matrix_rank(standard)) if p else 0
    rows = []
    for i, field in enumerate(fields):
        value = r2 = None
        if n < 3 or n <= p:
            status = 'INSUFFICIENT_COMPLETE_ROWS'
        elif i not in active:
            status = 'CONSTANT_FEATURE'
        else:
            j = active.index(i)
            target = standard[:, j]
            predictors = np.delete(standard, j, axis=1)
            residual = target - predictors @ np.linalg.lstsq(predictors, target, rcond=None)[0] if p > 1 else target
            fraction = float(np.dot(residual, residual) / np.dot(target, target))
            fraction = min(1.0, max(0.0, fraction))
            r2 = 1 - fraction
            if fraction <= 1e-12:
                status = 'PERFECT_OR_NEAR_LINEAR_DEPENDENCE'
            else:
                value = 1 / fraction
                status = 'OK'
        rows.append(dict(scope='train', level=level, feature=field, total_rows=len(values), complete_rows=n, excluded_rows=len(values)-n, active_features=p, design_rank=rank, r_squared=r2, vif=value, status=status))
    return rows


def analyse(lines, groups, plan):
    """Describe the whole dataset and investigate the proposed training subset."""
    pairs, vifs, counts = [], [], []
    for scope in ('all', 'train'):
        selected = [row for key, row in lines.items() if scope == 'all' or plan[key]['partition'] == 'train']
        signs = [sign for row in selected for sign in groups[row['line_id']]]
        for level, rows in (('line', selected), ('sign', signs)):
            fields = FIELDS[level]
            values = matrix(rows, fields)
            pairs.extend(correlations(values, fields, scope, level))
            counts.append(dict(scope=scope, level=level, rows=len(rows), image_hashes=len({row['image_sha256'] for row in rows if row['image_sha256']})))
            if scope == 'train':
                vifs.extend(variance_inflation(matrix(rows, VIF_FIELDS[level]), VIF_FIELDS[level], level))
    return pairs, vifs, counts


def heatmap(rows, fields):
    """Build a readable colour matrix with numerical values and pair counts."""
    lookup = {(r['feature_x'], r['feature_y']): r for r in rows}
    header = '<tr><th>Feature</th>' + ''.join(f'<th scope="col" title="{reporting.text(f)}">{i+1}</th>' for i, f in enumerate(fields)) + '</tr>'
    body = []
    for i, x in enumerate(fields):
        cells = []
        for y in fields:
            row = lookup[x, y]
            value = row['correlation']
            if value is None:
                colour, label = '#edf0f0', '—'
            else:
                base = (39, 112, 156) if value >= 0 else (177, 79, 65)
                rgb = tuple(round(255+(c-255)*abs(value)) for c in base)
                colour, label = f'rgb{rgb}', f'{value:.2f}'
            ink = '#fff' if value is not None and abs(value) > .75 else '#24343c'
            detail = reporting.text(f'{x} / {y}: {label}; n={row["paired_rows"]}; {row["status"]}')
            cells.append(f'<td style="background:{colour};color:{ink};text-align:center;white-space:nowrap" title="{detail}">{label}</td>')
        body.append(f'<tr><th scope="row">{i+1}. {reporting.text(x)}</th>{"".join(cells)}</tr>')
    return '<p>Red = negative · white = near zero · blue = positive · grey = unavailable. Hover for pair counts.</p><div class="scroll"><table>' + header + ''.join(body) + '</table></div>'


def render(pairs, vifs, counts, hashes):
    """Show correlation matrices, training VIF and audit information."""
    sections = [reporting.section('Analysis coverage', reporting.table(('Scope', 'Level', 'Rows', 'Image hashes'), ([r[k] for k in ('scope', 'level', 'rows', 'image_hashes')] for r in counts)))]
    for scope in ('train', 'all'):
        for level, fields in FIELDS.items():
            for method in ('pearson', 'spearman'):
                rows = [r for r in pairs if (r['scope'], r['level'], r['method']) == (scope, level, method)]
                sections.append(reporting.section(f'{scope.title()} / {level} / {method.title()}', heatmap(rows, fields)))
    for level in FIELDS:
        rows = [r for r in vifs if r['level'] == level]
        sections.append(reporting.section(f'Training {level} VIF', reporting.paragraph('VIF = 1/(1 − R²). Values above 5 or 10 are common investigation flags, not removal rules. A blank VIF is undefined or numerically dependent.') + reporting.table(('Feature', 'Complete rows', 'Design rank', 'VIF', 'Status'), ((r['feature'], r['complete_rows'], f'{r["design_rank"]}/{r["active_features"]}', f'{r["vif"]:.3f}' if r['vif'] is not None else '—', r['status']) for r in rows))))
    sections.append(reporting.section('Limitations and provenance', ''.join(reporting.paragraph(x) for x in LIMITATIONS) + reporting.paragraph(json.dumps(hashes, sort_keys=True))))
    return reporting.document('MEH feature analysis', 'Pearson, Spearman and training-only VIF — provisional data', sections)


def run(spatial, partitions, output):
    """Verify frozen inputs and save a new analysis without changing them."""
    spatial, partitions, output = (Path(p).resolve() for p in (spatial, partitions, output))
    curriculum.require(not any(output.is_relative_to(p) for p in (spatial, partitions)), 'Output must be outside input directories')
    if output.exists():
        raise FileExistsError(f'Existing evidence retained: {output}')
    upstream, lines, groups, spatial_hashes = curriculum.load_inputs(spatial)
    plan, partition_hashes = balance.read_partitions(partitions, lines, groups, spatial_hashes, upstream['input_hashes'])
    pairs, vifs, counts = analyse(lines, groups, plan)
    hashes = dict(spatial=spatial_hashes, partitions=partition_hashes)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (('correlations.csv', pairs), ('vif.csv', vifs), ('analysis_coverage.csv', counts)):
        with (output / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    reporting.write_report(output / 'report.html', render(pairs, vifs, counts, hashes))
    modules = (Path(__file__), Path(curriculum.__file__), Path(balance.__file__), Path(balance.partitioning.__file__), Path(reporting.__file__), Path(profiler.__file__))
    summary = dict(version=VERSION, experiment='MEH_FEATURE_ANALYSIS', created_utc=datetime.now(timezone.utc).isoformat(), numpy_version=np.__version__, input_hashes=hashes, code_hashes={p.name: curriculum.sha(p.read_bytes()) for p in modules}, coverage=counts, vif_features=VIF_FIELDS, training_vif=vifs, trainingDataApproved=False, databaseImportApproved=False, limitations=LIMITATIONS, output_hashes={p.name: curriculum.sha(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()})
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return summary


def main():
    """Run feature analysis using the local experiment directories."""
    parser = argparse.ArgumentParser(description='Analyse numerical geometry feature relationships')
    parser.add_argument('--spatial', type=Path, default=curriculum.EXPERIMENTS / 'e05b-spatial-complexity-v1')
    parser.add_argument('--partitions', type=Path, default=curriculum.EXPERIMENTS / 'e06a-dataset-partitioning-v1')
    parser.add_argument('--output', type=Path, default=curriculum.EXPERIMENTS / 'meh-feature-analysis-v1')
    args = parser.parse_args()
    print(json.dumps(run(args.spatial, args.partitions, args.output), indent=2, allow_nan=False), flush=True)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
