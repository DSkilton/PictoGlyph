"""Describe source-level script coverage without inventing image-level labels."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments.inventory_common import digest, new_output, write_csv, finish
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def read_unique(path, key):
    """Read a small catalogue and reject ambiguous duplicate source keys."""
    rows = {}
    with Path(path).open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            name = row[key]
            if not name or name in rows:
                raise ValueError(f'Missing or duplicate key: {name}')
            rows[name] = row
    return rows


def coverage(profile, catalogue):
    """Keep declared targets separate from confirmed record-level metadata."""
    inventory = read_unique(profile, 'source')
    sources = read_unique(catalogue, 'source')
    result = []
    for source, row in sorted(inventory.items()):
        meta = sources.get(source, {})
        targets = json.loads(meta.get('targets') or '[]')
        if not isinstance(targets, list) or not all(isinstance(v, str) for v in targets):
            raise ValueError(f'Invalid catalogue targets: {source}')
        fields = {k: meta.get(k, '') for k in ('licence', 'data_kind', 'landing')}
        result.append({'source': source, 'valid_records': int(row['valid']), 'catalogue_match': bool(meta), 'declared_targets': json.dumps(targets, ensure_ascii=False), 'target_count': len(targets), **fields})
    return result


def analyse(profile, catalogue, output):
    """Report source assertions and metadata gaps weighted by image records."""
    output = new_output(output, profile, catalogue)
    rows = coverage(profile, catalogue)
    columns = ['source', 'valid_records', 'catalogue_match', 'declared_targets', 'target_count', 'licence', 'data_kind', 'landing']
    write_csv(output/'source_metadata.csv', columns, ([r[k] for k in columns] for r in rows))
    fields = {'Catalogue match': lambda r: r['catalogue_match'], 'Declared targets': lambda r: r['target_count'] > 0, 'Licence text': lambda r: bool(r['licence'].strip()), 'Data kind': lambda r: bool(r['data_kind'].strip()), 'Landing page': lambda r: bool(r['landing'].strip())}
    counts = [(name, sum(bool(check(r)) for r in rows), sum(r['valid_records'] for r in rows if check(r))) for name, check in fields.items()]
    total = sum(r['valid_records'] for r in rows)
    write_csv(output/'metadata_coverage.csv', ['field', 'sources_present', 'valid_records_in_sources_present'], counts)
    targets = Counter()
    for r in rows:
        values = json.loads(r['declared_targets'])
        targets[values[0] if len(values)==1 else 'Multiple declared targets' if values else 'No declared target'] += r['valid_records']
    write_csv(output/'declared_target_counts.csv', ['source_declared_target', 'valid_records'], sorted(targets.items()))
    figures = FigureCollection(output)
    figures.bars('source_metadata', 'Source-level metadata coverage', [c[0] for c in counts], {'Present':[c[1] for c in counts], 'Absent':[len(rows)-c[1] for c in counts]}, stacked=True)
    figures.bars('record_weighted_metadata', 'Records within sources with catalogue metadata', [c[0] for c in counts], {'Present at source level':[c[2] for c in counts], 'Absent at source level':[total-c[2] for c in counts]}, stacked=True)
    top = targets.most_common(15)
    figures.bars('declared_targets', 'Source-declared targets (top 15)', [v[0] for v in top], {'Image records':[v[1] for v in top]})
    return finish(output, figures, 'Multiscript source coverage', ['Exact source-name joins only. Missing catalogue rows are not evidence that metadata does not exist.','A declared target is a source assertion, not a verified image label. Multi-target sources are kept together, not counted once per target.','Licence text presence is not permission. Record-level period, material, location, object identity and rights remain unassessed.'], {'profile_sha256':digest(profile), 'catalogue_sha256':digest(catalogue), 'sources':len(rows), 'valid_records':total, 'coverage':{n:{'sources':s,'records':v} for n,s,v in counts}, 'record_level_metadata_assessed':False})


def main():
    """Run the catalogue coverage analysis."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--catalogue', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); analyse(a.profile, a.catalogue, a.output)


if __name__ == '__main__': main()
