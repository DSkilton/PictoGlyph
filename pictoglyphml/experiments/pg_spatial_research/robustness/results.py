"""Produce separate tables for old measurements, new trajectories and retrieval."""
import csv
from collections import defaultdict
from statistics import fmean

from ...pg_extended_research.common import json_write
from ..recognition.metrics import aggregate
from . import dashboard, manuscripts


def _csv(path, rows):
    entries = iter(rows)
    first = next(entries, None)
    if first is None:
        return
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(entries)
    tmp.replace(path)


def first_pass(out, previous, context):
    groups, contrasts = manuscripts.analyse(previous)
    _csv(out / 'p1-manuscripts.csv', groups)
    _csv(out / 'p1-contrasts.csv', contrasts)
    json_write(out / 'context.json', context)
    _csv(out / 'context.csv', context['rows'])
    main = [r for r in contrasts if r['reference'] == 'damaged' and r['ratio'] == .4]
    if main:
        print('P1 · Original NCA 8 → 16 at 40% vs damaged')
        for row in main:
            print(f"  {row['group']}  n={row['n']}  {row['mean_delta_pp']:+.2f} pp")
        print(f"  Equal manuscript weight {main[0]['equal_group_delta_pp']:+.2f} pp")
    print(f"Prior contextual evidence · {context['status']} {context['summary']}")
    return groups, contrasts


def _mean(values):
    return None if None in values else fmean(values)


def _summarise(records):
    by_shape, by_setting, policies = defaultdict(list), defaultdict(list), defaultdict(list)
    detail = []
    keys = ('shape', 'ratio', 'model', 'train_steps', 'steps')
    for record in records:
        by_shape[record['shape']].append(record)
        setting = tuple(record[k] for k in keys)
        by_setting[setting].append(record)
        for row in record['policies']:
            detail.append({**dict(zip(keys, setting)), 'seed': record['seed'], **row})
            policies[setting, row['policy']].append(row)
    summaries, gated = [], []
    for shape, items in by_shape.items():
        for row in aggregate(items):
            current = dict(shape=shape, **row)
            runs = by_setting[tuple(current[k] for k in keys)]
            for field in runs[0]['pixels']:
                current[field] = _mean([r['pixels'][field] for r in runs])
            summaries.append(current)
    for (setting, policy), items in policies.items():
        row = dict(zip(keys, setting), policy=policy, seeds=len(items), n=items[0]['n'])
        for field in items[0]:
            if field not in ('n', 'policy', 'fold_choices'):
                row['mean_' + field] = _mean([r[field] for r in items])
        gated.append(row)
    return summaries, gated, detail


def _retrieval(records):
    buckets = defaultdict(list)
    for r in records:
        if 'retrieval' in r:
            buckets[r['shape'], r['ratio']].append(r['retrieval'])
    for (shape, ratio), items in sorted(buckets.items()):
        clean, damaged = items[0]['clean'], items[0]['damaged']
        after = _mean([item['restored']['top1'] for item in items])
        before = damaged['top1']
        yield dict(shape=shape, ratio=ratio, seeds=len(items), n=clean['n'], supported=clean['supported'],
                   clean_top1=clean['top1'], damaged_top1=before, mean_top1=after,
                   mean_delta_pp=None if None in (after, before) else 100 * (after - before))


def _neighbours(records, rows):
    for r in records:
        if 'retrieval' not in r:
            continue
        for i, query in enumerate(rows):
            result = dict(shape=r['shape'], ratio=r['ratio'], seed=r['seed'], query_id=query['id'],
                          query_group=query['group'], query_label=query['label'])
            for condition, match in r['retrieval'].items():
                j = match['indices'][i]
                neighbour = rows[j] if j >= 0 else {}
                for key in ('id', 'group', 'label'):
                    result[f'{condition}_{key}'] = neighbour.get(key)
                result[condition + '_cosine'] = match['similarities'][i] if neighbour else None
            yield result


def _replay(records, anchors):
    for row in records:
        key = row['name'], row['ratio'], row['steps']
        if row['shape'] != 'square' or key not in anchors:
            continue
        changes = {}
        for stage in ('clean', 'damaged', 'restored'):
            changes[stage] = sum(x != y for x, y in zip(anchors[key][stage], row['predictions'][stage], strict=True))
        yield dict(name=key[0], ratio=key[1], steps=key[2], **changes)


def finish(out, records, rows, p1, context, anchors, warnings):
    replay = list(_replay(records, anchors))
    if len(replay) != len(anchors):
        raise ValueError('Incomplete square replay controls')
    changed = sum(any(r[k] for k in ('clean', 'damaged', 'restored')) for r in replay)
    if changed:
        warnings.append(f'{changed} square controls differ from prior predictions. Inspect replay.csv before comparing runs.')
    examples = [r['example'] for r in records if 'example' in r]
    retrieval = list(_retrieval(records))
    if not retrieval or any(r['mean_delta_pp'] is None for r in retrieval):
        warnings.append('Cross-manuscript retrieval unavailable for some or all settings. Inspect gallery size and coverage.')
    comparisons, policies, detail = _summarise(records)
    groups, contrasts = manuscripts.analyse(records)
    for name, values in [('replay', replay), ('comparisons', comparisons), ('confidence', policies),
                         ('confidence-seeds', detail), ('manuscripts', groups), ('contrasts', contrasts),
                         ('retrieval', retrieval), ('neighbours', _neighbours(records, rows))]:
        _csv(out / f'{name}.csv', values)
    html = dashboard.render(*p1, comparisons, policies, examples, context, warnings, retrieval=retrieval)
    tmp = out / 'index.html.tmp'
    tmp.write_text(html, encoding='utf8')
    tmp.replace(out / 'index.html')
    result = dict(status='COMPLETED_DEVELOPMENT', reserved_test_evaluated=False, validation=len(rows),
                  manuscripts=len({r['group'] for r in rows}), evaluations=len(records), comparisons=len(comparisons),
                  replay_controls=len(replay), replay_disagreements=changed, warnings=warnings,
                  context_audit=context['summary'], retrieval_settings=len(retrieval))
    json_write(out / 'summary.json', result)
    print(f"Completed {len(records)} evaluations · {len(comparisons)} settings · {changed}/{len(replay)} replay controls differ")
    for warning in warnings:
        print(f'Warning · {warning}')
    print(f"Local report · {out / 'index.html'}")
