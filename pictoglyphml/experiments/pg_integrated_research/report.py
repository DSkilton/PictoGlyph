"""Aggregate only matched experiments, always keeping controls and missing evidence visible."""
from __future__ import annotations

import csv
from statistics import fmean

from ..pg_extended_research.common import json_write

LABELS = {'P11': 'Cross-script shape anchors', 'P12': 'Geographic proximity', 'P13': 'Earlier sign use',
          'P14': 'Shared-name site links', 'P14b': 'Roman transport model', 'P15': 'Editorial categories', 'P16': 'Translation ranking',
          'P17': 'Blind translation cues', 'P18': 'Hidden letter recovery', 'P18b': 'From restoration to translation cues'}
COLUMNS = ('corpus', 'phase', 'metric', 'status', 'n', 'selected_groups', 'full_groups', 'selected_mean', 'selected_min',
           'selected_max', 'full', 'difference', 'selected_control', 'full_control', 'common_n',
           'common_selected_mean', 'common_full', 'note')


def summarise(studies):
    for name, results in studies.items():
        selected = [d for k, d in results.items() if k != 'full']
        full = results['full']
        if not selected or any(s['validation'] != full['validation'] for s in selected):
            raise ValueError('Training arms must share validation groups')
        for phase in LABELS:
            if phase not in full:
                continue
            f = full[phase]
            samples = [s[phase] for s in selected]
            row = dict(corpus=name, phase=phase, metric=f['metric'], n=f['n'], full_groups=full['train']['groups'],
                       selected_groups=selected[0]['train']['groups'], note=f['note'], status='BLOCKED_DATA')
            if f['status'] != 'COMPLETE' or any(s['status'] != 'COMPLETE' for s in samples):
                failures = [k for k,d in results.items() if d[phase]['status'] != 'COMPLETE']
                problem = results[failures[0]][phase]
                row['note'] = ', '.join(failures) + ' · ' + problem.get('reason', problem['note'])
                if f['status']=='COMPLETE':
                    row.update(full=f['value'], full_control=f['baseline'])
                yield row
                continue
            if not f.get('validation_keys_sha256') or any((s['n'], s['metric'], s['validation_keys_sha256']) !=
                    (f['n'], f['metric'], f['validation_keys_sha256']) for s in samples):
                raise ValueError(f'Unmatched validation cases for {name} {phase}')
            values = [s['value'] for s in samples]
            row.update(status='COMPLETE', selected_mean=fmean(values), selected_min=min(values), selected_max=max(values),
                       full=f['value'], difference=f['value']-fmean(values), selected_control=fmean(s['baseline'] for s in samples),
                       full_control=f['baseline'])
            if 'gains' in f:
                common = sorted(set(f['gains']).intersection(*(s['gains'] for s in samples)))
                row['common_n'] = len(common)
                if common:
                    row.update(common_selected_mean=fmean(s['gains'][g] for g in common for s in samples),
                               common_full=fmean(f['gains'][g] for g in common))
            yield row


def _csv(path, columns, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(([r.get(k) for k in columns] if isinstance(r,dict) else r) for r in rows)
    tmp.replace(path)


def write(out, state):
    rows = list(summarise(state['studies']))
    json_write(out/'summary.json', dict(state, comparisons=rows))
    _csv(out/'summary.csv', COLUMNS, rows)
    single = []
    changes = []
    for name, results in state['studies'].items():
        for arm, result in results.items():
            for phase in LABELS:
                if phase not in result:
                    continue
                d = result[phase]
                single.append([name, arm, phase, result['train']['groups'], result['train']['tokens'], d['status'],
                               d['n'], d.get('supported'), d['metric'], d['value'], d['baseline'], d.get('validation_keys_sha256')])
                for key, data in d.get('ablations', {}).items():
                    changes.append([name, arm, key, d['n'], data['top1'], data['fixed'], data['broken'],
                                    data.get('equal_group_top1'), data.get('pilot_top1'), data.get('remaining_top1')])
    _csv(out/'runs.csv', ['corpus','arm','phase','groups','tokens','status','n','supported','metric','score','control','validation_sha256'], single)
    _csv(out/'ablations.csv', ['corpus','arm','method','n','top1','fixed','broken','equal_group_top1','pilot_top1','remaining_top1'], changes)
    from .page import page
    path = out/'index.html.tmp'
    path.write_text(page(state, rows), encoding='utf8')
    path.replace(out/'index.html')
