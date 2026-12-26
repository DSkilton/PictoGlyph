"""Turn completed experiment results into traceable research figures."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import random
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from pictoglyphml.experiments.visualisation_charts import FigureCollection


SUPPORTED = {'E05b', 'E05c', 'E06a', 'MEH_DATASET_PROFILE', 'MEH_DATASET_BALANCE', 'MEH_FEATURE_ANALYSIS'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(source):
    """Verify all recorded output bytes before using any result table."""
    raw = (source / 'summary.json').read_bytes()
    summary = json.loads(raw)
    if summary.get('experiment') not in SUPPORTED or summary.get('version') != '1.0.0':
        raise ValueError('Unsupported experiment or summary version')
    if summary.get('trainingDataApproved') is not False or summary.get('databaseImportApproved') is not False:
        raise ValueError('Unexpected approval flags in source analysis')
    hashes = summary['output_hashes']
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Missing recorded output hashes')
    tables = {}
    for name, expected in hashes.items():
        if Path(name).name != name or name in ('', '.', '..', 'summary.json'):
            raise ValueError('Invalid recorded output path')
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or linked output: {name}')
        data = path.read_bytes()
        if digest(data) != expected:
            raise ValueError(f'Output checksum mismatch: {name}')
        if name.endswith('.csv'):
            tables[name] = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
    return summary, digest(raw), tables


def number(value):
    if value in ('', None):
        return float('nan')
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Non-finite numeric value')
    return result


def nice(value):
    return value.replace('_', ' ')


def slug(value):
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def feature_figures(charts, tables):
    """Render every correlation matrix and training-only VIF comparison."""
    rows = tables['correlations.csv']
    for scope, level, method in sorted({(r['scope'], r['level'], r['method']) for r in rows}):
        selected = [r for r in rows if (r['scope'], r['level'], r['method']) == (scope, level, method)]
        labels = list(dict.fromkeys(r['feature_x'] for r in selected))
        pairs = {(r['feature_x'], r['feature_y']): r for r in selected}
        if len(pairs) != len(selected) or set(pairs) != {(a,b) for a in labels for b in labels}:
            raise ValueError('Incomplete or duplicate correlation matrix')
        matrix = [[number(pairs[a,b]['correlation']) if pairs[a,b]['status']=='OK' else float('nan') for b in labels] for a in labels]
        if any(abs(v)>1.0000000001 for row in matrix for v in row if math.isfinite(v)):
            raise ValueError('Correlation outside valid range')
        counts = [[int(pairs[a,b]['paired_rows']) for b in labels] for a in labels]
        charts.heatmap(f'{method}_{scope}_{level}', f'{method.title()} correlation — {scope}, {level}', [nice(s) for s in labels], matrix, counts, 'Grey or blank cells are undefined, not zero. Hover for paired observation counts. Descriptive associations, not causal evidence.')
    for level in sorted({r['level'] for r in tables['vif.csv']}):
        rows = [r for r in tables['vif.csv'] if r['level']==level and r['scope']=='train']
        finite = [r for r in rows if r['status']=='OK']
        excluded = [f'{r["feature"]}: {r["status"]}' for r in rows if r['status']!='OK']
        charts.bars(f'vif_train_{level}', f'Training VIF — {level}', [nice(r['feature']) for r in finite], {'VIF':[number(r['vif']) for r in finite], 'Reference (5)':[5]*len(finite)}, 'Variance inflation factor', 'Reference value is a heuristic, not an automatic removal rule. Non-finite or excluded: '+('; '.join(excluded) or 'none'))


def profile_figures(charts, tables):
    """Show recorded histograms, missingness and five-number summaries."""
    rows = tables['histograms.csv']
    for level, feature in sorted({(r['level'], r['feature']) for r in rows}):
        selected = [r for r in rows if r['level']==level and r['feature']==feature]
        bins = list(dict.fromkeys(r['bin'] for r in selected))
        scopes = list(dict.fromkeys(r['scope'] for r in selected))
        series = {s:[next((int(r['count']) for r in selected if r['scope']==s and r['bin']==b),0) for b in bins] for s in scopes}
        charts.bars(f'hist_{level}_{slug(feature)}', f'{nice(feature).title()} — {level}', bins, series, note='Recorded bins have unequal widths; bars show counts, not probability density. All includes proposed and held.')
    rows = tables['numeric_profiles.csv']
    for level in sorted({r['level'] for r in rows}):
        selected = [r for r in rows if r['level']==level and r['scope']=='all']
        charts.bars(f'missing_{level}', f'Numeric feature missingness — {level}', [nice(r['feature']) for r in selected], {'Present':[int(r['present']) for r in selected], 'Missing':[int(r['missing']) for r in selected]}, stacked=True, note='Missing or not applicable is not zero.')
        for r in selected:
            if int(r['present']) and all(r[k] for k in ('minimum','q1','median','q3','maximum')):
                charts.bars(f'quantiles_{level}_{slug(r["feature"])}', f'{nice(r["feature"]).title()} — {level} quantiles', ['Minimum','Q1','Median','Q3','Maximum'], {'Value':[number(r[k]) for k in ('minimum','q1','median','q3','maximum')]}, 'Feature value', 'Five-number summary, not a Tukey boxplot. Extreme values are retained.')
    groups = [r for r in tables['group_concentration.csv'] if r['level']=='sign']
    charts.bars('image_concentration', 'Image concentration — sign observations', [r['scope'] for r in groups], {'Distinct image hashes':[int(r['groups']) for r in groups], 'Effective image groups':[number(r['effective_groups']) for r in groups]}, 'Groups', 'Effective groups measure concentration, not statistical independence.')


def balance_figures(charts, tables):
    """Show common and rare source labels without treating them as verified classes."""
    rows = tables['class_frequency.csv']
    for scope in ('all','proposed','train'):
        selected = sorted((r for r in rows if r['scope']==scope), key=lambda r:int(r['rank']))
        top = selected[:20]
        charts.bars(f'class_top_{scope}', f'Top source labels — {scope}', [r['source_gardiner'] for r in top], {'Occurrences':[int(r['count']) for r in top]}, note='Source-provided Gardiner strings; identities are not independently verified.')
        if selected:
            charts.lines(f'class_cumulative_{scope}', f'Cumulative class frequency — {scope}', {'Cumulative share':([int(r['rank']) for r in selected],[100*number(r['cumulative_share']) for r in selected])}, 'Class rank', 'Cumulative occurrence share (%)', 'Classes ranked by frequency; no resampling performed.')
    rows = tables['scope_summary.csv']
    charts.bars('class_rarity', 'Source label rarity across scopes', [r['scope'] for r in rows], {'Singletons':[int(r['singletons']) for r in rows], '2–5 occurrences':[int(r['rare_classes_1_to_5'])-int(r['singletons']) for r in rows], '6+ occurrences':[int(r['classes'])-int(r['rare_classes_1_to_5']) for r in rows]}, 'Distinct labels', stacked=True)
    rows = tables['class_partition_coverage.csv']
    charts.bars('class_coverage', 'Evaluation labels absent from training', ['validation','test'], {'Seen in training':[sum(int(r[s])>0 and int(r['train'])>0 for r in rows) for s in ('validation','test')], 'Absent from training':[sum(int(r[s])>0 and int(r['train'])==0 for r in rows) for s in ('validation','test')]}, 'Distinct labels', stacked=True, note='Provisional partition audit only; do not tune on final test data.')


def curriculum_figures(charts, tables):
    rows = tables['method_comparison.csv']
    methods = list(dict.fromkeys(r['method'] for r in rows))
    charts.bars('curriculum_methods','Difficulty methods — proposed lines',methods,{d:[sum(int(r['lines']) for r in rows if r['method']==m and r['difficulty']==d) for m in methods] for d in ('EASY','MODERATE','COMPLEX')}, 'Lines', stacked=True, note='Exploratory heuristics, not validated difficulty labels.')


def partition_figures(charts, tables):
    rows = tables['partition_summary.csv']
    charts.bars('partition_stages','Curriculum stages by provisional partition',[r['partition'] for r in rows],{f'Stage {i}':[int(r[f'stage_{i}']) for r in rows] for i in range(1,5)},'Lines',stacked=True, note='Exact-image grouping only; not approved for training.')
    charts.bars('partition_signs','Symbols by provisional partition',[r['partition'] for r in rows],{'Signs':[int(r['signs']) for r in rows]},'Sign regions')


def spatial_figures(charts, tables):
    rows = tables['sign_metrics.csv']
    for a,b in (('max_iou','max_intersection_over_smaller'),('nearest_gap_px','nearest_gap_normalized')):
        pairs = [(number(r[a]),number(r[b])) for r in rows if r[a] and r[b]]
        sample = random.Random(17).sample(pairs,min(3000,len(pairs)))
        if sample:
            x,y = map(list,zip(*sample))
            charts.scatter(f'spatial_{a}_{b}', f'{nice(a)} versus {nice(b)}',x,y,nice(a),nice(b),f'Fixed-seed sample of {len(sample):,} from {len(pairs):,} paired observations; full-data correlations are in the feature analysis.')
    for field in ('relative_area','max_intersection_over_smaller','nearest_gap_normalized'):
        groups = {d:[number(r[field]) for r in rows if r['difficulty']==d and r[field]] for d in ('EASY','MODERATE','COMPLEX')}
        charts.boxplots(f'spatial_box_{field}',f'{nice(field).title()} by difficulty',groups,nice(field),'Descriptive all-staged geometry; difficulty is derived partly from these features, so separation is not independent validation.')
    counts = Counter(r['difficulty'] for r in rows)
    charts.bars('sign_difficulty','Staged sign difficulty',list(counts),{'Signs':list(counts.values())}, note='Geometry heuristic, not pixel overlap or ground truth.')
    counts = Counter(r['curriculum_status'] for r in tables['line_metrics.csv'])
    charts.bars('line_eligibility','Line eligibility',list(counts),{'Lines':list(counts.values())},note='Proposed lines are not approved.')
    rows = tables['review_by_difficulty.csv']
    charts.bars('geometry_review','Human geometry review by difficulty',[r['difficulty'] for r in rows],{s:[int(r[s]) for r in rows] for s in ('accepted','rejected','uncertain')},stacked=True,note='Page-balanced single-reviewer sample; not identity validation.')


RENDERERS = {'MEH_FEATURE_ANALYSIS':feature_figures, 'MEH_DATASET_PROFILE':profile_figures, 'MEH_DATASET_BALANCE':balance_figures, 'E05c':curriculum_figures, 'E06a':partition_figures, 'E05b':spatial_figures}


def run(source, output):
    """Write a separate figure bundle without changing completed evidence."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use a new output directory outside the source results')
    summary, source_hash, tables = read_source(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.visualisation-', dir=output.parent))
    try:
        charts = FigureCollection(temporary)
        RENDERERS[summary['experiment']](charts, tables)
        if not charts.figures:
            raise ValueError('No supported figures in source results')
        charts.write_report(f'PictoGlyph — {summary["experiment"]}', ['Figures derived from verified, frozen result tables. No models fitted or data approved.', f'Source summary SHA-256: {source_hash}', *summary.get('limitations', [])])
        manifest = dict(version='1.0.0', experiment='EXPERIMENT_VISUALISATION', created_utc=datetime.now(timezone.utc).isoformat(), source_experiment=summary['experiment'], source_summary_sha256=source_hash, source_output_hashes=summary['output_hashes'], source_directory=str(source), code_hashes={name:digest((Path(__file__) if name == 'experiment_visualisation.py' else Path(__file__).resolve().parents[1] / 'experiments' / name).read_bytes()) for name in ('experiment_visualisation.py','visualisation_charts.py')}, libraries={name:version(name) for name in ('numpy','matplotlib','seaborn','plotly')}, figures=charts.figures, trainingDataApproved=False, databaseImportApproved=False, limitations=['Checksums establish consistency with the provided summary, not authenticity of source labels.','Figures are derived from previously calculated results; no new model or data analysis.'], output_hashes={p.name:digest(p.read_bytes()) for p in sorted(temporary.iterdir()) if p.is_file()})
        (temporary/'summary.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        temporary.rename(output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description='Export dissertation figures and an interactive report from a completed experiment.')
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    try:
        summary = run(args.source,args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1,f'{exc}\n')
    print(f'Generated {len(summary["figures"])} figures in {args.output}')


if __name__ == '__main__':
    main()
