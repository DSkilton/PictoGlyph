"""Read-only inventory and evidence coverage audit; never approve a training release."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import pg_observations as o
from . import pg_research_common as c

FIELDS = o.FIELDS
CONTEXT = {'writing_style': ('style',), 'chronology': ('period', 'date_from', 'date_to'), 'geography': ('region', 'place', 'latitude', 'longitude'), 'material': ('material',), 'culture': ('culture',), 'religion': ('religion',), 'trade_routes': ('trade_routes',)}
SOURCES = {
    'MMM': ('scripts/egyptian-mmm', 'scripts/mmm-hieroglyphs', 'manifests/mmm-v1', 'manifests/egyptian-mmm-v1'),
    'MEH': ('scripts/egyptian-meh', 'manifests/egyptian-annotations-v2'),
    'MuMMy': ('scripts/egyptian-mummy',),
    'MET': ('manifests/met-catalogue', 'manifests/met-catalogue-v2', 'met-pilot'),
    'Fitzwilliam': ('iiif/fitzwilliam-nakhtefmut-e100-1896',),
    'SigLA': ('ancient-batch3/sigla', 'scripts/sigla'),
    'Paleo-Hebrew': ('ancient-batch3/paleo-hebrew', 'scripts/paleo-hebrew'),
    'DeepScribe': ('scripts/elamite-deepscribe', 'scripts/elamite-deepscribe-pfa-full'),
    'PharaLex': ('scripts/pharalex-reference',),
    'Context resources': ('context', 'trade', 'translation_keys'),
}
MISSING = {'', 'unknown', 'unc', 'none', 'null', 'n/a', 'nan', 'not recorded', 'unidentified'}


def present(value):
    if value is None or isinstance(value, bool): return False
    if isinstance(value, str): return value.strip().lower() not in MISSING
    if isinstance(value, (list, dict)): return bool(value)
    return True


def key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def assertion(meta, field):
    a = meta.get(field, {})
    if not isinstance(a, dict): return 'INVALID', None
    status = a.get('status', 'NOT_RECORDED')
    if status in ('VERIFIED', 'SOURCE_RECORDED', 'UNCERTAIN', 'MODEL_SUGGESTED'):
        if not present(a.get('value')) or not present(a.get('source')): return 'INVALID', None
        return status, key(a['value'])
    return (status if status in ('NOT_RECORDED', 'NOT_APPLICABLE') else 'INVALID'), None


def coverage(rows, fields, get_assertion):
    result = []
    for field in fields:
        statuses, values, sources = Counter(), set(), set()
        for row in rows:
            status, value, source = get_assertion(row, field)
            statuses[status] += 1
            if value is not None: values.add(value)
            if source: sources.add(source)
        result.append({'field': field, 'records': len(rows), 'verified': statuses['VERIFIED'], 'source_recorded': statuses['SOURCE_RECORDED'], 'uncertain': statuses['UNCERTAIN'], 'model_suggested': statuses['MODEL_SUGGESTED'], 'not_recorded': statuses['NOT_RECORDED'], 'not_applicable': statuses['NOT_APPLICABLE'], 'invalid': statuses['INVALID'], 'conflict': statuses['CONFLICT'], 'distinct_reported_values': len(values), 'distinct_sources': len(sources)})
    return result


def explicit(meta, field):
    status, value = assertion(meta, field)
    return status, value, key(meta[field]['source']) if value is not None else None


def reviewed(obs):
    r = obs.get('review') or {}
    return obs.get('grouping_status') == 'REVIEWED' and all(present(obs.get(k)) for k in ('artefact_id', 'inscription_id')) and all(present(r.get(k)) for k in ('reviewer', 'review_evidence')) and r.get('boxes_reviewed') == 'YES' and bool(obs.get('geometry_eligible'))


def rights(obs):
    r = obs.get('review') or {}
    return r.get('rights_reviewed') == 'YES' and present(r.get('rights_evidence'))


def linked(obs, sign, field):
    own = explicit(sign['metadata'], field)
    parent = explicit(obs['metadata'], field)
    if own[1] is not None and parent[1] is not None and own[1] != parent[1]: return 'CONFLICT', None, None
    if own[0] != 'NOT_RECORDED': return own
    if reviewed(obs) and valid_geometry(obs, sign): return parent
    return own


def valid_geometry(obs, sign):
    box = sign.get('bbox')
    image = obs['source_image']
    try:
        w, h = (int(str(image[k])) for k in ('width','height'))
    except (KeyError, ValueError, TypeError):
        return False
    return isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box) and type(w) is int and type(h) is int and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h and str(image.get('orientation')) == '1'


def feasibility(pairs, manifest, fields):
    eligible = defaultdict(list)
    for obs, sign in pairs:
        if obs['partition'] not in ('reference', 'validation') or not reviewed(obs) or not rights(obs) or not valid_geometry(obs, sign) or not present(sign.get('catalogue_code')): continue
        if any(linked(obs, sign, f)[0] == 'CONFLICT' for f in fields): continue
        vals = tuple(linked(obs, sign, f)[1] if linked(obs, sign, f)[0] == 'VERIFIED' else None for f in fields)
        if any(v is not None for v in vals): eligible[obs['partition']].append((obs, sign, vals))
    ref, val = eligible['reference'], eligible['validation']
    # Count labelled sign support, not validated reading order or parallel-inscription relevance.
    def label(r): return (r[0]['source_image']['dataset'], r[1]['catalogue_code'])
    reference_labels = {label(r) for r in ref}
    matched = [r for r in val if label(r) in reference_labels]
    def components(rows): return len({r[0]['source_image']['split_group'] for r in rows})
    def artefacts(rows): return len({r[0]['artefact_id'] for r in rows})
    distinct = len({r[2] for r in ref})
    gate = manifest.get('review_gate_passed') is True
    preliminary = gate and distinct >= 2 and components(ref) >= 2 and artefacts(ref) >= 2 and components(matched) >= 2 and artefacts(matched) >= 2 and len({label(r) for r in matched}) >= 2
    return {'reference_signs': len(ref), 'validation_signs': len(val), 'supported_validation_signs': len(matched), 'reference_groups': components(ref), 'validation_supported_groups': components(matched), 'reference_artefacts': artefacts(ref), 'validation_supported_artefacts': artefacts(matched), 'reference_distinct_context_patterns': distinct, 'supported_validation_classes': len({label(r) for r in matched}), 'release_gate_recorded': gate, 'status': 'PRELIMINARY_COUNTS_MET_REVIEW_REQUIRED' if preliminary else 'INSUFFICIENT_REVIEWED_EVIDENCE', 'training_approved': False}


def inspect_export(path):
    records, manifest = o.load_export(path)
    # Do not inspect test metadata, labels or images for development decisions.
    records = [r for r in records if r['partition'] != 'test']
    if len({s['occurrence_id'] for r in records for s in r['occurrences']}) != sum(len(r['occurrences']) for r in records): raise ValueError('Repeated development occurrence ID')
    report, matrix, experiments, review_queue = [], [], [], []
    grouped = defaultdict(list)
    for obs in records: grouped[obs['source_image']['dataset']].append(obs)
    for dataset, obs_list in sorted(grouped.items()):
        pairs = [(obs, s) for obs in obs_list for s in obs['occurrences']]
        report.append({'export': str(path), 'dataset': dataset, 'observations': len(obs_list), 'signs': len(pairs), 'geometry_valid_signs': sum(valid_geometry(a,b) for a,b in pairs), 'reviewed_observations': sum(reviewed(r) for r in obs_list), 'rights_reviewed_observations': sum(rights(r) for r in obs_list), 'artefact_ids_present': sum(present(r.get('artefact_id')) for r in obs_list), 'inscription_ids_present': sum(present(r.get('inscription_id')) for r in obs_list), 'source_groups': len({r['source_image'].get('split_group') for r in obs_list if present(r['source_image'].get('split_group'))}), 'reference_observations': sum(r['partition']=='reference' for r in obs_list), 'validation_observations': sum(r['partition']=='validation' for r in obs_list), 'unassigned_observations': sum(r['partition']=='unassigned' for r in obs_list)})
        for scope, rows, getter in [('observation', obs_list, lambda r,f: explicit(r['metadata'],f)), ('direct_sign', pairs, lambda r,f: explicit(r[1]['metadata'],f)), ('sign_with_reviewed_parent', pairs, lambda r,f: linked(*r,f))]:
            for partition in ('all_development', 'reference', 'validation', 'unassigned'):
                selected = rows if partition == 'all_development' else [r for r in rows if (r if scope=='observation' else r[0])['partition']==partition]
                if selected:
                    matrix.extend({'export': str(path), 'dataset': dataset, 'scope': scope, 'partition': partition, **r} for r in coverage(selected, FIELDS, getter))
        for name, fields in CONTEXT.items(): experiments.append({'export':str(path), 'dataset':dataset, 'context':name, **feasibility(pairs, manifest, fields)})
        experiments.append({'export':str(path), 'dataset':dataset, 'context':'surrounding_signs', 'status':'READING_ORDER_AND_NEIGHBOUR_LABEL_REVIEW_REQUIRED', 'training_approved':False})
        for obs in obs_list:
            gaps = [f for f in ('material','region','place','period','date_from','date_to') if assertion(obs['metadata'],f)[0]!='VERIFIED']
            if gaps or not reviewed(obs) or not rights(obs):
                review_queue.append({'export':str(path),'dataset':dataset,'observation_id':obs['observation_id'],'revision_sha256':obs['revision_sha256'],'partition':obs['partition'],'source_image_sha256':obs['source_image']['image_sha256'],'source_image_path':obs['source_image'].get('image_path'),'artefact_id':obs.get('artefact_id'),'inscription_id':obs.get('inscription_id'),'group_review_required':not reviewed(obs),'rights_review_required':not rights(obs),'fields_requiring_verification':';'.join(gaps)})
    return report, matrix, experiments, review_queue, manifest['observations_sha256']


def mmm_audit(cache):
    profile = json.loads((cache/'embedding_profile.json').read_text())
    fingerprint = profile.pop('profile_sha256')
    if hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()!=fingerprint or c.sha(cache/'split.csv')!=profile['split_sha256']: raise ValueError('MMM profile or split checksum mismatch')
    rows = [r for r in c.read_csv(cache/'split.csv') if r['benchmark_status']=='ELIGIBLE']
    c.audit_rows(rows)
    dev = [r for r in rows if r['partition']!='test']
    def source(r,f): return ('SOURCE_RECORDED',key(r[f]),'MMM split manifest') if present(r.get(f)) else ('NOT_RECORDED',None,None)
    # Flat source fields are not verified archaeological assertions.
    matrix = [{'export':str(cache),'dataset':'MMM','scope':'flat_source_record','partition':part,**x} for part in ('reference','validation') for x in coverage([r for r in dev if r['partition']==part],FIELDS,source)]
    return matrix, {'reference':sum(r['partition']=='reference' for r in dev),'validation':sum(r['partition']=='validation' for r in dev),'reference_components':len({r['document_component'] for r in dev if r['partition']=='reference'}),'validation_components':len({r['document_component'] for r in dev if r['partition']=='validation'}),'split_sha256':profile['split_sha256'],'note':'Source labels/metadata only; not verified artefact associations. No vectors or test results loaded.'}


def meh_manifest_audit(path):
    # Raw annotation rows are not confirmed inscriptions; do not infer joins from filenames.
    counts = Counter()
    pages = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'level','status','image_sha256'}.issubset(reader.fieldnames or []): raise ValueError('Unexpected MEH manifest schema')
        for row in reader:
            if any(str(row.get(f,'')).strip().lower() in ('test','heldout','held_out') for f in ('partition','source_split','split')): continue
            counts[(row['level'],row['status'])] += 1
            if row['level']=='sign' and present(row.get('image_sha256')): pages.add(row['image_sha256'])
    return {'path':str(path),'sha256':c.sha(path),'row_status_counts':[{'level':level,'status':status,'rows':n} for (level,status),n in sorted(counts.items())],'sign_source_image_hashes':len(pages),'note':'Raw manifest counts only; rows without explicit partition are not training-approved. No sign labels or historical values extracted.'}


def mummy_stage_audit(path):
    counts = Counter(); total = 0
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip(): continue
            row=json.loads(line)
            if row.get('source_split')!='train': continue
            total += 1
            counts[(row.get('granularity','unknown'),row.get('association_status','unknown'))]+=1
    return {'path':str(path),'sha256':c.sha(path),'source_train_records':total,'association_counts':[{'granularity':g,'status':s,'records':n} for (g,s),n in sorted(counts.items())],'note':'Whole-image pair staging only. Source train is not a reviewed PictoGlyph partition. No test rows, translations or labels reported.'}


def met_audit(path):
    columns = ('Medium','Object Date','Object Begin Date','Object End Date','Period','Culture','Country','Region','City','Geography Type','Excavation')
    counts = Counter(); values = defaultdict(set); total = 0
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip(): continue
            r = json.loads(line); m = r.get('metadata',{})
            if m.get('Department')!='Egyptian Art' or r.get('publicDomainReportedByCsv') is not True: continue
            total += 1
            for field in columns:
                if present(m.get(field)): counts[field]+=1; values[field].add(key(m[field]))
    return [{'dataset':'MET','scope':'screened_catalogue_candidates_NOT_sign_links','field':f,'records':total,'reported':counts[f],'distinct_reported_values':len(values[f])} for f in columns]


def inventory(root, exp):
    rows = [{'dataset':name,'path':str(root/p),'exists':(root/p).exists(),'scope':'PATH_INVENTORY_ONLY'} for name, paths in SOURCES.items() for p in paths]
    manifests = [{'path':str(p),'bytes':p.stat().st_size} for p in sorted((root/'manifests').rglob('*')) if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.csv','.json','.jsonl','.tsv','.parquet')]
    exports = [str(p.parent) for p in sorted(exp.glob('*/observations.jsonl')) if (p.parent/'manifest.json').is_file()]
    releases = [str(p) for p in sorted(exp.glob('*/readiness.json'))]
    return rows, manifests, exports, releases


def write_csv(path, rows, default_fields):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or default_fields
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def table(title, rows):
    if not rows: return f'<section><h2>{html.escape(title)}</h2><p>No records audited.</p></section>'
    fields = list(dict.fromkeys(k for r in rows for k in r))
    esc = lambda v: html.escape(str(v if v is not None else ''))
    return '<section><h2>'+esc(title)+'</h2><div class="scroll"><table><tr>'+''.join('<th>'+esc(f)+'</th>' for f in fields)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(r.get(f,''))+'</td>' for f in fields)+'</tr>' for r in rows)+'</table></div></section>'


def run(root, exp, output, exports, cache=None, stage=None):
    root, exp, output = map(lambda p: Path(p).resolve(), (root,exp,output))
    exports = [Path(p).resolve() for p in exports]
    if not root.is_dir() or not exp.is_dir(): raise ValueError('Dataset and experiment roots must exist')
    if output.exists() or output.is_relative_to(root) or any(output.is_relative_to(p) for p in exports) or (cache and output.is_relative_to(Path(cache).resolve())) or (stage and output.is_relative_to(Path(stage).resolve())): raise ValueError('Choose a fresh output directory outside inputs')
    inv, manifests, found, stages = inventory(root,exp)
    summaries, matrix, experiments, queue, fingerprints = [], [], [], [], {}
    for p in exports:
        a,b,d,e,h = inspect_export(p);summaries.extend(a);matrix.extend(b);experiments.extend(d);queue.extend(e);fingerprints[str(p)]=h
        print(f'Audited {p.name}: {sum(r["signs"] for r in a)} development signs',flush=True)
    mmm = None
    if cache:
        a,mmm = mmm_audit(Path(cache));matrix.extend(a)
    met_path = root/'manifests/met-catalogue-v2/met-candidates.jsonl'
    met = met_audit(met_path) if met_path.is_file() else []
    if met: fingerprints[str(met_path)] = c.sha(met_path)
    meh_path = root/'manifests/egyptian-annotations-v2/meh_manifest.csv'
    meh = meh_manifest_audit(meh_path) if meh_path.is_file() else None
    mummy = mummy_stage_audit(Path(stage)/'mummy_pairs.jsonl') if stage else None
    output.mkdir(parents=True,exist_ok=False)
    files = {'dataset_inventory.csv':(inv,['dataset','path','exists','scope']), 'manifest_inventory.csv':(manifests,['path','bytes']), 'observation_summary.csv':(summaries,['export','dataset','observations','signs']), 'metadata_coverage.csv':(matrix,['export','dataset','scope','partition','field']), 'context_feasibility.csv':(experiments,['export','dataset','context','status','training_approved']), 'review_queue.csv':(queue,['export','observation_id','revision_sha256']), 'museum_catalogue_coverage.csv':(met,['dataset','scope','field','records','reported'])}
    for name,(rows,fields) in files.items(): write_csv(output/name,rows,fields)
    notes = ['Exports are audited separately; do not sum different revisions or overlapping datasets.', 'No automatic historical joins, approvals, training, image verification or inference of missing fields.', 'Only explicitly VERIFIED assertions with source references qualify for the preliminary context counts; software does not authenticate the claims.', 'Parent assertions count towards signs only after recorded grouping and box review. Conflicts are not resolved automatically.', 'Counts are feasibility screens, not proof of sufficient sample size or independence. Review actual images, rights, class/field confounding, source groups, near duplicates and task-specific labels before training.', 'MEH raw manifest counts and optional MuMMy source-train staging counts are separate from verified observation coverage. Other datasets are path/manifest inventory only until their adapters or reviewed exports are supplied. MET geography columns are catalogue values, not verified findspots.', 'No test metadata or labels included in reports; existing export and split integrity checks read their records but do not score them.', 'Surrounding signs require separately reviewed reading order and query-time available neighbour evidence.']
    c.write_json(output/'summary.json',{'status':'DEVELOPMENT_EVIDENCE_AUDIT_ONLY','training_approved':False,'root':str(root),'experiments_root':str(exp),'input_fingerprints':fingerprints, 'mmm_split_sha256':mmm['split_sha256'] if mmm else None,'implementation_sha256':c.sha(__file__),'available_observation_exports':found,'available_readiness_reports':stages,'audited_exports':list(map(str,exports)),'mmm':mmm,'meh_raw_manifest':meh,'mummy_staging':mummy,'notes':notes})
    links = ' · '.join(f'<a href="{name}">{name}</a>' for name in files)
    body = '<h1>PictoGlyph · Historical evidence audit</h1><p>Development only. No training approval.</p><p>'+links+'</p>'+table('Observation summaries',summaries)+table('Context feasibility',experiments)+table('Metadata coverage (all development records and MMM partitions)',[r for r in matrix if r['partition']=='all_development' or r['dataset']=='MMM'])+table('MEH raw annotation counts',meh['row_status_counts'] if meh else [])+table('MuMMy source train staging only',mummy['association_counts'] if mummy else [])+table('MET catalogue candidates only',met)+table('Dataset inventory',inv)+'<section><h2>Limitations</h2><ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in notes)+'</ul></section>'
    (output/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Historical evidence audit</title><style>body{font:15px system-ui;background:#f2f1ed;color:#263d43;margin:24px}section{background:white;padding:16px;margin:16px 0;border-radius:8px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{background:#e5e9e5}a{color:#346b74}</style>'+body+'</html>',encoding='utf-8')
    print(f'Open {output / "index.html"}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--observations',type=Path,nargs='*',default=[]);p.add_argument('--cache',type=Path);p.add_argument('--stage',type=Path,help='Optional existing MuMMy staging directory with mummy_pairs.jsonl')
    a=p.parse_args();run(a.root,a.experiments,a.output,a.observations,a.cache,a.stage)


if __name__ == '__main__': main()
