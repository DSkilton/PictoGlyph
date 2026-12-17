"""Build combined observation candidates and test visible surrounding-sign context on MEH."""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import metadata_enrichment as m
from pictoglyphml.embeddings import observation_embeddings as e
from . import observation_features as f
from . import observation_learning as learning
from . import observations as o
from . import release as release
from . import research_common as c


def mummy_candidates(root, stage):
    root = root.resolve()
    base = (root / 'scripts/egyptian-mummy/extracted/MuMMy').resolve()
    sources, observations, issues = {}, [], Counter()
    seen = set()
    for row in release.jsonl(stage / 'mummy_pairs.jsonl'):
        if row['source_split'] != 'train':
            issues['reserved_source_test_excluded'] += 1
            continue
        if row['association_status'] != 'EXACT_FILENAME_CANDIDATE':
            issues[row['association_status']] += 1
            continue
        label_path = Path(row['label_path']).resolve(strict=True)
        expected = base / row['granularity'] / 'labels/train_labels.json'
        image = Path(row['image_path']).resolve(strict=True)
        if row['granularity'] not in ('clauses', 'paragraphs') or label_path != expected or not image.is_relative_to(base / row['granularity']):
            raise ValueError('Unexpected MuMMy training source path')
        if label_path not in sources:
            sources[label_path] = (c.sha(label_path), json.loads(label_path.read_text(encoding='utf-8-sig')))
        label_hash, labels = sources[label_path]
        idx = row['label_row']
        if type(idx) is not int or not 0 <= idx < len(labels) or label_hash != row['label_sha256'] or labels[idx] != row['source_record'] or c.sha(image) != row['image_sha256']:
            raise ValueError('MuMMy source evidence changed since staging')
        raw = labels[idx]
        if raw['file_name'] != image.name or row['record_id'] in seen:
            raise ValueError('MuMMy source identity mismatch')
        seen.add(row['record_id'])
        if not isinstance(raw.get('gardiner'), str) or not raw['gardiner'].strip():
            issues['missing_sequence'] += 1
            continue
        with Image.open(image) as im:
            width, height = im.size
            orientation = im.getexif().get(274, 1)
        obs = {'schema_version': 1, 'observation_id': row['record_id'], 'artefact_id': None, 'inscription_id': None, 'partition': 'unassigned', 'grouping_status': 'PROVISIONAL_MUMMY_SEQUENCE', 'review': None, 'source_image': {'image_path': str(image), 'image_sha256': row['image_sha256'], 'width': width, 'height': height, 'orientation': str(orientation), 'dataset': 'MuMMy', 'split_group': None}, 'source_lines': [], 'metadata': {'script': m.assertion('Egyptian hieroglyphic', str(label_path), source_field='gardiner', label_sha256=label_hash)}, 'occurrences': [], 'reading_order': None, 'geometry_eligible': False, 'sequence_evidence': {'gardiner_raw': raw['gardiner'], 'source_tokens': raw['gardiner'].split('-'), 'transliteration': raw.get('transliteration'), 'translation': raw.get('translation'), 'source_record': raw, 'label_path': str(label_path), 'label_row': idx, 'label_sha256': label_hash, 'source_split': 'train', 'granularity': row['granularity'], 'association_status': row['association_status'], 'source_document_id': None, 'token_localisation': 'NOT_RECORDED'}, 'training_approved': False}
        obs['revision_sha256'] = o.digest(obs)
        observations.append(obs)
    return observations, dict(issues)


def group_pages(observations):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for obs in observations:
        src = obs['source_image']
        page = 'image:' + src['image_sha256']
        find(page)
        if src.get('split_group'):
            union(page, 'group:' + str(src['dataset']) + ':' + str(src['split_group']))
    return {obs['observation_id']: find('image:' + obs['source_image']['image_sha256']) for obs in observations}


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def distance(a, b):
    return sum(((a[i] + a[i+2]) - (b[i] + b[i+2]))**2 for i in (0, 1))


def samples(observations, vectors, evidence, neighbours):
    groups = group_pages(observations)
    hash_groups = defaultdict(set)
    for obs in observations:
        for s in obs['occurrences']:
            hash_groups[evidence[s['occurrence_id']]['crop_png_sha256']].add(groups[obs['observation_id']])
    excluded = {h for h, g in hash_groups.items() if len(g) > 1}
    samples, skipped = [], Counter()
    for obs in observations:
        available = [s for s in obs['occurrences'] if evidence[s['occurrence_id']]['crop_png_sha256'] not in excluded]
        skipped['cross_group_exact_crop_occurrences'] += len(obs['occurrences']) - len(available)
        for sign in available:
            oid = sign['occurrence_id']
            raw = sign.get('catalogue_code') or ''
            label = raw.removeprefix('Gardiner:')
            if not raw.startswith('Gardiner:') or not m.canonical(label):
                skipped['unknown_or_qualified_target'] += 1
                continue
            same_crop = evidence[oid]['crop_png_sha256']
            candidates = [s for s in available if s['occurrence_id'] != oid and not overlaps(s['bbox'], sign['bbox']) and evidence[s['occurrence_id']]['crop_png_sha256'] != same_crop]
            candidates.sort(key=lambda s: (distance(sign['bbox'], s['bbox']), s['occurrence_id']))
            context = candidates[:neighbours]
            if not context:
                skipped['no_nonoverlapping_neighbour'] += 1
                continue
            ids = [s['occurrence_id'] for s in context]
            samples.append({'occurrence_id': oid, 'observation_id': obs['observation_id'], 'group': groups[obs['observation_id']], 'label': label, 'image': vectors[oid], 'context': f.pooled(np.stack([vectors[i] for i in ids])), 'context_ids': ids, 'metadata': obs['metadata']})
    return samples, dict(skipped), len(excluded)


def split_samples(rows, seed, fraction):
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 3:
        raise ValueError('Need at least three distinct page/source groups for provisional validation')
    rng = np.random.default_rng(seed)
    count = min(len(groups)-2, max(1, round(fraction * len(groups))))
    val_groups = set(rng.permutation(groups)[:count])
    return [r for r in rows if r['group'] not in val_groups], [r for r in rows if r['group'] in val_groups]


def arrays(rows, encoder):
    image = np.stack([r['image'] for r in rows]).astype(np.float32)
    context = np.stack([r['context'] for r in rows]).astype(np.float32)
    meta = np.stack([encoder.transform(r['metadata']) for r in rows])
    return image, np.concatenate((context, meta), axis=1)


def rank_scores(scores, classes, labels):
    return learning.ranking(scores, classes, labels)


def class_scores(similarity, reference_labels, classes):
    labels = np.asarray(reference_labels)
    return np.stack([similarity[:, labels == label].max(axis=1) for label in classes], axis=1)


def train_model(x, y, q, classes, seed, epochs, device):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, len(classes))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    xt = torch.from_numpy(x).to(device)
    yt = torch.from_numpy(y).to(device)
    weights = np.bincount(y, minlength=len(classes)).astype(np.float32)**-.5
    loss = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        for inds in np.array_split(rng.permutation(len(y)), max(1, int(np.ceil(len(y)/64)))):
            idx = torch.as_tensor(inds, device=device)
            opt.zero_grad(set_to_none=True)
            loss(model(xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        scores = model(torch.from_numpy(q).to(device)).cpu().numpy()
    return scores, model.cpu().state_dict()


def experiment(rows, output, seeds, epochs, device, validation_fraction, split_seed):
    reference, validation = split_samples(rows, split_seed, validation_fraction)
    classes = sorted({r['label'] for r in reference})
    if len(classes) < 2:
        raise ValueError('Need at least two reference classes')
    labels = [r['label'] for r in validation]
    ref_labels = [r['label'] for r in reference]
    encoder = f.MetadataEncoder([r['metadata'] for r in reference])
    x, ctx = arrays(reference, encoder)
    q, qc = arrays(validation, encoder)
    y = np.asarray([classes.index(label) for label in ref_labels], dtype=np.int64)
    result = {'reference': len(reference), 'validation': len(validation), 'reference_groups': len({r['group'] for r in reference}), 'validation_groups': len({r['group'] for r in validation}), 'reference_classes': len(classes), 'validation_classes': len(set(labels)), 'unsupported_queries': sum(label not in classes for label in labels), 'metadata_encoder': encoder.profile(), 'baseline': {}, 'runs': [], 'aggregate': {}}
    c.write_json(output/'classes.json', classes)
    m.csv_out(output/'pilot_partitions.csv', ['occurrence_id','observation_id','group','label','partition','context_ids'], ({k:r[k] for k in ('occurrence_id','observation_id','group','label')} | {'partition':p,'context_ids':json.dumps(r['context_ids'])} for p, rs in [('reference',reference),('validation',validation)] for r in rs))
    unit = lambda z: z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    visual = q @ x.T
    contextual = unit(qc) @ unit(ctx).T
    predictions = []

    def report(name, scores, seed=None):
        metrics = rank_scores(scores, classes, labels)
        for row, rank in zip(validation, np.argsort(-scores, axis=1, kind='stable')):
            matches = np.flatnonzero(np.asarray(classes)[rank] == row['label'])
            predictions.append({'method':name,'seed':seed,'occurrence_id':row['occurrence_id'],'label':row['label'],'first_rank':int(matches[0])+1 if len(matches) else None,'candidates':[classes[i] for i in rank[:10]]})
        return metrics

    for name, scores in [('visual_cosine',visual),('context_cosine',contextual),('late_fusion_25',.75*visual+.25*contextual)]:
        result['baseline'][name] = report(name, class_scores(scores, ref_labels, classes))
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shuffled = ctx[rng.permutation(len(ctx))]
        shuffled_q = qc[rng.permutation(len(qc))]
        configs = [('image_only',np.zeros_like(ctx),np.zeros_like(qc)),('real_combined',ctx,qc),('shuffled_context',shuffled,shuffled_q)]
        run = {'seed':seed}
        for name, a, b in configs:
            scores, state = train_model(np.concatenate((x,a),axis=1),y,np.concatenate((q,b),axis=1),classes,seed,epochs,device)
            run[name] = report(name,scores,seed)
            torch.save(state, output/f'{name}-{seed}.pt')
            print(f'{seed} {name}: {run[name]}', flush=True)
        result['runs'].append(run)
    for name in ('image_only','real_combined','shuffled_context'):
        result['aggregate'][name] = {key:{'mean':float(np.mean([r[name][key] for r in result['runs']])), 'std':float(np.std([r[name][key] for r in result['runs']],ddof=1 if len(seeds)>1 else 0))} for key in ('top_1','top_5','top_10','mrr','macro_top_1')}
    with (output/'predictions.jsonl').open('x',encoding='utf-8') as stream:
        for row in predictions: stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','stage','observations','embeddings','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--neighbours',type=int,default=4)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--seeds',nargs='+',type=int,default=[17,42,73])
    p.add_argument('--split-seed',type=int,default=17)
    p.add_argument('--validation-fraction',type=float,default=.25)
    p.add_argument('--device',default='cpu')
    p.add_argument('--modality-fusion',action='store_true',help='Run separate learned encoders on the same provisional split')
    p.add_argument('--fusion-context',nargs='+',choices=('metadata','surrounding'),default=['metadata','surrounding'])
    p.add_argument('--fusion-dimension',type=int,default=256)
    p.add_argument('--fusion-plots',action='store_true')
    a = p.parse_args()
    if a.epochs<1 or a.neighbours<1 or len(set(a.seeds))!=len(a.seeds) or not 0<a.validation_fraction<.5:
        p.error('Invalid experiment parameters')
    all_obs, manifest = o.load_export(a.observations)
    eligible, vectors, profile = e.load(a.embeddings,a.observations)
    if any(r['partition']!='unassigned' for r in all_obs):
        raise ValueError('This pilot accepts provisional observations only; use reviewed release for final evaluation')
    evidence = {r['occurrence_id']:r for r in release.jsonl(a.embeddings/'crop_evidence.jsonl')}
    for obs in eligible:
        for sign in obs['occurrences']:
            if evidence[sign['occurrence_id']]['observation_id'] != obs['observation_id']:
                raise ValueError('Embedding ownership mismatch')
    mummy, excluded = mummy_candidates(a.root,a.stage)
    out = release.fresh(a.output,a.root,a.stage,a.observations,a.embeddings)
    combined = out/'combined_observations'; combined.mkdir()
    release.write_export(combined,copy.deepcopy(all_obs)+mummy,{'parent_observations_sha256':manifest['observations_sha256'],'mummy_pairs_sha256':c.sha(a.stage/'mummy_pairs.jsonl'),'cached_meh_embeddings':{'parent_export':str(a.observations.resolve()),'directory':str(a.embeddings.resolve()),'profile_sha256':c.sha(a.embeddings/'embedding_profile.json'),'vectors_sha256':profile['vectors_sha256'],'evidence_sha256':profile['evidence_sha256']},'note':'Provisional candidates only. MEH has boxed signs; MuMMy has unlocalised source sequences. No reserved MuMMy test records included.'})
    release.review_template(all_obs+mummy,combined)
    rows, skipped, duplicate_hashes = samples(eligible,vectors,evidence,a.neighbours)
    summary = {'status':'PROVISIONAL_DEVELOPMENT_ONLY','combined_observations':len(all_obs)+len(mummy),'meh_observations':len(all_obs),'mummy_train_candidates':len(mummy),'mummy_exclusions':excluded,'training_approved':False,'historical_context_validated':False,'experiment_task':'Predict the unverified source glyph label using its cached image embedding, with or without neighbouring visible glyph embeddings and allowed metadata. No identity, catalogue names, transliteration or translation used as features.','limitations':['MEH line groupings and source labels are provisional; page/source-group split is not confirmed artefact-disjoint.','Exact crop hashes shared across groups excluded before feature construction; near-duplicate and artefact leakage remain unverified.','MuMMy is staged, not used in the MEH experiment; no per-token boxes or independent document IDs.','Fixed development split and epochs; not a held-out final evaluation.','Metadata is sparse; combined comparison measures surrounding visual context plus recorded allowed metadata, not rich historical context.'],'source_hashes':{'observations':manifest['observations_sha256'],'embedding_profile':c.sha(a.embeddings/'embedding_profile.json'),'vectors':profile['vectors_sha256'],'crop_evidence':profile['evidence_sha256'],'mummy_pairs':c.sha(a.stage/'mummy_pairs.jsonl'),'implementation':c.sha(__file__)},'parameters':{'neighbours':a.neighbours,'epochs':a.epochs,'seeds':a.seeds,'split_seed':a.split_seed,'validation_fraction':a.validation_fraction,'device':a.device},'excluded_cross_group_crop_hashes':duplicate_hashes,'skipped_targets':skipped,'eligible_targets':len(rows)}
    c.write_json(out/'preparation.json',summary)
    if a.modality_fusion:
        reference, validation = split_samples(rows,a.split_seed,a.validation_fraction)
        ordered=reference+validation
        n=len(reference)
        encoder=f.MetadataEncoder([r['metadata'] for r in reference])
        x=np.stack([r['image'] for r in ordered]);meta=np.stack([encoder.transform(r['metadata']) for r in ordered]);neighbours=np.stack([r['context'] for r in ordered])
        revisions={r['observation_id']:r['revision_sha256'] for r in all_obs}
        index=[{'id':r['occurrence_id'],'observation_id':r['observation_id'],'revision_sha256':revisions[r['observation_id']],'label':r['label'],'group':r['group'],'partition':'reference' if i<n else 'validation','context_ids':r['context_ids']} for i,r in enumerate(ordered)]
        c.write_json(out/'fusion_metadata_encoder.json',encoder.profile())
        c.write_json(out/'fusion_provenance.json',{'parent_source_hashes':summary['source_hashes'],'learning_implementation_sha256':c.sha(learning.__file__),'feature_implementation_sha256':c.sha(f.__file__),'feature_fit':'reference only','visual_context':'mean of up to four non-overlapping visible neighbours; no reading-order claim','data_status':'PROVISIONAL_DEVELOPMENT_ONLY'})
        summary['modality_fusion']={}
        for context in dict.fromkeys(a.fusion_context):
            target=out/f'fusion_{context}'
            inputs=neighbours if context=='surrounding' else np.zeros((len(ordered),0),np.float32)
            summary['modality_fusion'][context]=learning.run_modality_fusion(target,x,meta,inputs,[r['label'] for r in ordered],[r['group'] for r in ordered],index,n,a.seeds,a.epochs,torch.device(a.device),a.fusion_dimension)
            if a.fusion_plots:learning.fusion_plots(target,a.seeds[0])
    else:
        summary['experiment'] = experiment(rows,out,a.seeds,a.epochs,torch.device(a.device),a.validation_fraction,a.split_seed)
    c.write_json(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
