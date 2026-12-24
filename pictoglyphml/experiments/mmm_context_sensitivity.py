from __future__ import annotations

import argparse
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pictoglyphml.experiments import mmm_context_ranking as context
from pictoglyphml.experiments import mmm_mvp as mvp
from pictoglyphml.experiments import mmm_mvp_cached as cached


WEIGHTS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05)
PRIOR_STRENGTH = 20.0


def run(manifest, cache, audit, output):
    manifest, cache, audit, output = map(Path, (manifest, cache, audit, output))
    mvp.require(not output.exists() and not any(output.resolve().is_relative_to(p.resolve()) for p in (manifest.parent, cache, audit)), 'Choose a new output directory outside inputs')
    rows, summary, key = cached.load_inputs(manifest, cache)
    audit_report, audit_hash = context.verify_audit(manifest, cache, audit, rows, summary, key)
    refs = [r for r in rows if r['partition'] == 'reference']
    queries = [r for r in rows if r['partition'] == 'validation']
    classes = sorted({r['gardiner_label'] for r in refs})
    vectors = cached.load_vectors(cache, refs + queries, key)
    hashes = context.fingerprints(manifest, cache, key, audit_hash, vectors, context=context.__file__, sensitivity=__file__)
    parameters = {'alpha_grid': list(WEIGHTS), 'prior_strength': PRIOR_STRENGTH}
    selection = {'kind': 'validation_grid', 'metric': 'top_1', 'direction': 'MAXIMISE', 'tie_break': 'smaller_alpha'}
    output.mkdir(parents=True, exist_ok=False)
    with context.capture_validation(output, 'mmm_context_sensitivity', summary['seed'], hashes, parameters, selection) as record:
        baseline = context.visual_scores(refs, queries, vectors, classes)
        lifts = context.context_lifts(refs, classes, PRIOR_STRENGTH)
        y = [r['gardiner_label'] for r in queries]
        runs = []
        for index, alpha in enumerate(WEIGHTS):
            scores = context.adjust(baseline, queries, lifts, alpha)
            result = mvp.metrics(scores, y, classes, queries, output / f'alpha_{index}_predictions.csv')
            paired = context.paired_report(queries, classes, baseline, scores)
            runs.append({'alpha': alpha, **result['all_queries'], 'macro_top_1': result['macro_top_1_supported'], 'macro_f1': result['macro_f1_all'], 'helped': paired['overall']['helped'], 'harmed': paired['overall']['harmed'], 'paired': paired})
        selected = max(runs, key=lambda r: (r['top_1'], -r['alpha']))
        offsets = np.stack([lifts.get(r['style'], np.zeros(len(classes))) for r in queries])
        sorted_scores = np.sort(baseline, axis=1)
        report = {**hashes, 'partition': 'validation', 'seed': summary['seed'], 'reference_images': len(refs), 'query_images': len(queries), 'classes': len(classes), 'prior_strength': PRIOR_STRENGTH, 'selection_rule': 'Maximum validation Top-1; ties favour smaller alpha. Exploratory tuning after initial validation result; independent test evaluation required.', 'selected_alpha': selected['alpha'], 'selected_validation_top_1': selected['top_1'], 'unknown_style_queries': sum(r['style'] not in lifts for r in queries), 'median_visual_top_two_margin': float(np.median(sorted_scores[:, -1] - sorted_scores[:, -2])), 'median_context_offset_range_at_alpha_0_05': float(np.median(np.ptp(offsets * .05, axis=1))), 'results': runs, 'test_vectors_loaded': False, 'trainingDataApproved': False, 'databaseImportApproved': False, 'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(), 'numpy': np.__version__, 'limitations': audit_report['limitations'] + ['Style must be independently available at inference. Style and document are confounded. Same validation data used to choose alpha, so selected validation performance is not an unbiased final estimate. Source and cache immutability since audit assumed.']}
        results = {key: report[key] for key in ('selected_alpha', 'selected_validation_top_1')}
        context.complete_validation(output, record, report, [f'alpha_{i}_predictions.csv' for i in range(len(runs))], results)
    return report


def main():
    parser = argparse.ArgumentParser(description='Validation-only contextual weighting sensitivity analysis')
    for name in ('manifest', 'cache', 'audit', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.manifest, args.cache, args.audit, args.output)
    for row in report['results']:
        print(f"alpha={row['alpha']:.4f} top1={row['top_1']:.4f} macro_top1={row['macro_top_1']:.4f} helped={row['helped']} harmed={row['harmed']}")
    print(f"Selected validation alpha: {report['selected_alpha']}; reports: {args.output}")


if __name__ == '__main__':
    main()
