import argparse
import csv
import json
import math
import re
import statistics
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from pictoglyphml.experiments import experiment_reporting as reporting
from pictoglyphml.experiments.curriculum_difficulty_analysis import load_inputs, require, sha, PROPOSED


VERSION = '1.0.0'
EXPERIMENTS = Path('/mnt/e/ml/experiments/pictoglyph')
SIGN_FIELDS = ('line_signs', 'line_excluded_signs', 'max_iou', 'max_intersection_over_smaller', 'overlapping_neighbours', 'nearest_gap_px', 'nearest_gap_normalized', 'relative_area', 'outside_parent_fraction')
LINE_FIELDS = ('source_signs', 'staged_signs', 'excluded_signs', 'overlapping_pairs', 'overlap_pair_fraction', 'box_area_sum_over_line_area', 'signs_per_megapixel', 'max_iou', 'max_intersection_over_smaller', 'min_normalized_gap')
LIMITATIONS = [
    'Descriptive EDA of frozen MEH geometry outputs only; not an inventory of all PictoGlyph datasets.',
    'Counts describe source rows and staged annotations, not independent observations or verified sign classes.',
    'Image SHA-256 groups identify exact image content, not artefacts or documents. Blank hashes are counted separately and excluded from concentration denominators.',
    'Empty numeric cells are missing or not applicable; they are not zero. Review absence is not an error.',
    'Outlier counts use exploratory 1.5 IQR fences; no records are removed.',
    'Box overlap is not pixel overlap; summed box area is not union area.',
    'Whole-dataset profiles are for descriptive quality auditing, not feature selection or threshold tuning on a final test set.',
    'No image files, licences, sign identities or live source annotations verified. No training or database import approved.'
]


def quantile(sorted_values, probability):
    require(bool(sorted_values) and 0 <= probability <= 1, 'Invalid quantile')
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def numeric_values(rows, field):
    values = []
    for row in rows:
        raw = row[field]
        if raw == '':
            continue
        value = float(raw)
        require(math.isfinite(value) and value >= 0, f'Invalid numeric value in {field}: {raw}')
        values.append(value)
    return sorted(values)


def numeric_profile(rows, field):
    values = numeric_values(rows, field)
    n = len(values)
    result = dict(rows=len(rows), present=n, missing=len(rows)-n, zeros=values.count(0.0), minimum=None, p05=None, q1=None, median=None, q3=None, p95=None, maximum=None, mean=None, sample_sd=None, lower_fence=None, upper_fence=None, below_fence=None, above_fence=None)
    if not n:
        return result
    q1, q3 = quantile(values, .25), quantile(values, .75)
    lower, upper = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
    result.update(minimum=values[0], p05=quantile(values,.05), q1=q1, median=quantile(values,.5), q3=q3, p95=quantile(values,.95), maximum=values[-1], mean=statistics.fmean(values), sample_sd=statistics.stdev(values) if n>1 else None, lower_fence=lower, upper_fence=upper, below_fence=sum(v<lower for v in values), above_fence=sum(v>upper for v in values))
    return result


def histogram(values, edges):
    require(len(edges)>1 and all(a<b for a,b in zip(edges,edges[1:])), 'Invalid bin edges')
    counts = [0]*(len(edges)+1)
    for value in values:
        counts[bisect_right(edges,value)] += 1
    labels = [f'< {edges[0]:g}'] + [f'[{a:g}, {b:g})' for a,b in zip(edges,edges[1:])] + [f'>= {edges[-1]:g}']
    return list(zip(labels, counts))


def concentration(counts):
    missing = counts.get('', 0)
    require(all(not key or re.fullmatch(r'[0-9a-f]{64}', key) for key in counts), 'Invalid image SHA-256')
    values = sorted((v for key,v in counts.items() if key), reverse=True)
    total = sum(values)
    return dict(groups=len(values), rows=total+missing, rows_with_hash=total, rows_without_hash=missing, largest_share=values[0]/total if total else None, top_five_share=sum(values[:5])/total if total else None, effective_groups=1/sum((v/total)**2 for v in values) if total else None)


def analyse(lines, groups):
    profiles, categories, histograms, images, concentrations = [], [], [], [], []
    for scope in ('all', 'proposed', 'held'):
        selected = [r for r in lines.values() if scope=='all' or (r['curriculum_status']==PROPOSED)==(scope=='proposed')]
        signs = [s for r in selected for s in groups[r['line_id']]]
        for level, rows, fields, labels in [('sign',signs,SIGN_FIELDS,('difficulty','review_decision','review_reverification')), ('line',selected,LINE_FIELDS,('difficulty','curriculum_status'))]:
            for field in fields:
                profiles.append(dict(scope=scope,level=level,feature=field,**numeric_profile(rows,field)))
            for field in labels:
                for value,count in sorted(Counter(r[field] for r in rows).items()):
                    categories.append(dict(scope=scope,level=level,feature=field,value=value,count=count))
        for level, rows, field, edges in [('sign',signs,'max_intersection_over_smaller',[.000001,.01,.05,.15,.3,.5,1]),('sign',signs,'nearest_gap_normalized',[.000001,.01,.05,.15,.3,1]),('sign',signs,'relative_area',[.25,.5,1,2,4,8]),('line',selected,'staged_signs',[1,5,10,20,40,80])]:
            for label,count in histogram(numeric_values(rows,field),edges):
                histograms.append(dict(scope=scope,level=level,feature=field,bin=label,count=count))
        line_counts = Counter(r['image_sha256'] for r in selected)
        sign_counts = Counter(r['image_sha256'] for r in signs)
        for key in sorted(line_counts):
            images.append(dict(scope=scope,image_sha256=key,lines=line_counts[key],signs=sign_counts[key]))
        for level,counts in [('line',line_counts),('sign',sign_counts)]:
            concentrations.append(dict(scope=scope,level=level,**concentration(counts)))
    return {'numeric_profiles.csv':profiles,'categorical_counts.csv':categories,'histograms.csv':histograms,'image_group_counts.csv':images,'group_concentration.csv':concentrations}


def display(value):
    return '—' if value is None else f'{value:.5g}' if isinstance(value,float) else value


def report(data, hashes):
    sections = []
    for scope in ('all','proposed','held'):
        concentrations = [r for r in data['group_concentration.csv'] if r['scope']==scope]
        sections.append(reporting.section(scope.title()+' — image group concentration',reporting.table(['Level','Rows','Missing hash','Image groups','Largest known share','Top five known share','Effective groups'],[[r['level'],r['rows'],r['rows_without_hash'],r['groups'],display(r['largest_share']),display(r['top_five_share']),display(r['effective_groups'])] for r in concentrations])))
    for level in ('sign','line'):
        rows = [r for r in data['numeric_profiles.csv'] if r['scope']=='all' and r['level']==level]
        sections.append(reporting.section(level.title()+' numeric profiles',reporting.table(['Feature','Present','Missing','Zero','Min','Q1','Median','Q3','Max','Above IQR fence'],[[display(r[k]) for k in ('feature','present','missing','zeros','minimum','q1','median','q3','maximum','above_fence')] for r in rows])))
    for field in ('max_intersection_over_smaller','nearest_gap_normalized','relative_area','staged_signs'):
        rows = [r for r in data['histograms.csv'] if r['scope']=='all' and r['feature']==field]
        maximum = max((r['count'] for r in rows),default=1) or 1
        bars = ''.join(f'<div class="bar-row"><strong>{reporting.text(r["bin"])}</strong><div class="bar" role="img" aria-label="{r["count"]} records"><span style="width:{100*r["count"]/maximum:.5f}%;background:#347a62"></span></div><small>{r["count"]} records</small></div>' for r in rows)
        sections.append(reporting.section(field.replace('_',' ').title(),bars))
    sections.append(reporting.section('Categorical counts',reporting.table(['Scope','Level','Feature','Value','Count'],[[r[k] for k in ('scope','level','feature','value','count')] for r in data['categorical_counts.csv']])))
    sections.append(reporting.section('Limitations and provenance',''.join(reporting.paragraph(x) for x in LIMITATIONS)+reporting.table(['Input','SHA-256'],list(hashes.items()))))
    return reporting.document('MEH dataset profile','Descriptive geometry and coverage audit — no training approval',sections)


def run(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.is_relative_to(source), 'Output must be outside input directory')
    if output.exists():
        raise FileExistsError(f'Existing evidence retained: {output}')
    upstream, lines, groups, hashes = load_inputs(source)
    data = analyse(lines,groups)
    output.mkdir(parents=True,exist_ok=False)
    for name, rows in data.items():
        with (output/name).open('x',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    reporting.write_report(output/'report.html',report(data,hashes))
    summary = dict(version=VERSION, experiment='MEH_DATASET_PROFILE', created_utc=datetime.now(timezone.utc).isoformat(),input_hashes=hashes,code_hashes={name:sha(Path(__file__).with_name(name).read_bytes()) for name in ('dataset_profiler.py','curriculum_difficulty_analysis.py','experiment_reporting.py')},source_lines=upstream['source_lines'],staged_signs=upstream['staged_signs'],group_concentration=data['group_concentration.csv'],trainingDataApproved=False,databaseImportApproved=False,limitations=LIMITATIONS,output_hashes={name:sha((output/name).read_bytes()) for name in (*data,'report.html')})
    with (output/'summary.json').open('x',encoding='utf-8') as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Descriptive profile of frozen MEH geometry metrics')
    parser.add_argument('--input',type=Path,default=EXPERIMENTS/'e05b-spatial-complexity-v1')
    parser.add_argument('--output',type=Path,default=EXPERIMENTS/'meh-dataset-profile-v1')
    args = parser.parse_args()
    print(json.dumps(run(args.input,args.output),indent=2,allow_nan=False),flush=True)
    print('Output:',args.output,flush=True)


if __name__ == '__main__':
    main()
