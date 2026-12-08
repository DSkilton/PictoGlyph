from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalise(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(x).all() and np.isfinite(norms).all() and (norms > 0).all(), 'Invalid embedding')
    return x / norms


def audit(manifest, source_root, cache):
    split_path = cache / 'split.csv'
    summary = json.loads((cache / 'split_summary.json').read_text())
    profile = json.loads((cache / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    require(key == hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest(), 'Profile hash mismatch')
    require(summary['manifest_sha256'] == sha(manifest), 'Original manifest changed')
    require(profile['split_sha256'] == sha(split_path), 'Original split changed')
    original = read_csv(manifest)
    split = read_csv(split_path)
    originals = {r['relative_path']: r for r in original}
    require(len(originals) == len(original) == len(split) == len({r['relative_path'] for r in split}), 'Manifest/split path count mismatch')
    parts = ('reference', 'validation', 'test')
    groups = {k: defaultdict(set) for k in ('source_document', 'document_component', 'sha256')}
    labels_by_hash = defaultdict(set)
    for r in split:
        require(r['relative_path'] in originals and all(r.get(k) == v for k, v in originals[r['relative_path']].items()), 'Manifest/split row mismatch')
        require(r['partition'] in parts and r['benchmark_status'] in ('ELIGIBLE', 'DUPLICATE', 'CONFLICTING_LABELS'), 'Invalid partition/status')
        for k, values in groups.items():
            require(bool(r[k]), f'Missing {k}')
            values[r[k]].add(r['partition'])
        labels_by_hash[r['sha256']].add(r['gardiner_label'])
    for k, values in groups.items():
        require(all(len(p) == 1 for p in values.values()), f'Cross-partition overlap: {k}')
    active = [r for r in split if r['benchmark_status'] == 'ELIGIBLE']
    require(len({r['sha256'] for r in active}) == len(active), 'Duplicate eligible hashes')
    require(all(len(labels_by_hash[r['sha256']]) == 1 and r['gardiner_label'] for r in active), 'Conflicting/missing eligible label')
    root = source_root.resolve()
    for i, r in enumerate(active, 1):
        path = (root / r['relative_path']).resolve()
        require(path.is_relative_to(root) and path.is_file(), f'Missing/unsafe image path: {path}')
        require(sha(path) == r['sha256'], f'Image bytes changed: {path}')
        if i % 2000 == 0:
            print(f'Verified {i}/{len(active)} image hashes', flush=True)
    vectors = {}
    with sqlite3.connect((cache / 'embeddings.sqlite3').resolve().as_uri() + '?mode=ro', uri=True) as conn:
        for h, v, d, b in conn.execute('SELECT checksum, variant, dimension, vector FROM vectors WHERE profile=?', (key,)):
            if v in ('rgb', 'shape'):
                require(d > 0 and len(b) == 4*d, 'Invalid vector length')
                x = np.frombuffer(b, dtype='<f4')
                require(np.isfinite(x).all() and np.linalg.norm(x) > 0, 'Invalid vector values')
                vectors[h, v] = x
    dims = {v: {len(vectors[r['sha256'], v]) for r in active if (r['sha256'], v) in vectors} for v in ('rgb', 'shape')}
    require(all(len(d) == 1 for d in dims.values()), 'Inconsistent embedding dimensions')
    require(all((r['sha256'], v) in vectors for r in active for v in ('rgb', 'shape')), 'Missing cached vectors')
    counts = Counter(r['benchmark_status'] for r in split)
    require(dict(counts) == summary['counts'], 'Split status counts changed')
    ref_labels = {r['gardiner_label'] for r in active if r['partition'] == 'reference'}
    report = {'manifest_sha256': sha(manifest), 'split_sha256': sha(split_path), 'profile_sha256': key, 'code_sha256': sha(Path(__file__)), 'seed': summary['seed'], 'counts': dict(counts), 'partitions': {}, 'source_bytes_verified': len(active), 'document_hash_overlap': 0, 'cached_variants_complete': True, 'source_label_status': 'SOURCE_PROVIDED_NOT_INDEPENDENTLY_VERIFIED', 'declared_licence': 'CC BY-SA 4.0', 'publisher': 'https://github.com/imak-ai-lab/egyptian-hieroglyph-datasets', 'limitations': ['Near-duplicate and independent artefact identity checks not established.', 'Source labels are not independently verified.', 'Publisher licence declaration is not item-level rights verification.', 'No test evaluation in this program.'], 'trainingDataApproved': False, 'databaseImportApproved': False}
    for part in parts:
        rows = [r for r in active if r['partition'] == part]
        require(bool(rows), f'Empty {part}')
        expected = summary['partitions'][part]
        require(len(rows) == expected['images'], f'Partition size mismatch: {part}')
        report['partitions'][part] = {'images': len(rows), 'documents': len({r['source_document'] for r in rows}), 'components': len({r['document_component'] for r in rows}), 'labels': len({r['gardiner_label'] for r in rows}), 'unsupported_labels': sorted({r['gardiner_label'] for r in rows} - ref_labels), 'unsupported_images': sum(r['gardiner_label'] not in ref_labels for r in rows)}
    return active, vectors, report


def features(rows, vectors):
    return normalise(np.concatenate([normalise(np.stack([vectors[r['sha256'], v] for r in rows])) for v in ('rgb', 'shape')], axis=1))


def metrics(scores, labels, classes, rows, output):
    from sklearn.metrics import f1_score
    order = np.argsort(-scores, axis=1, kind='stable')
    ranked = np.asarray(classes)[order]
    y = np.array(labels)
    match = ranked == y[:, None]
    supported = np.isin(y, classes)
    ranks = np.where(match.any(axis=1), match.argmax(axis=1) + 1, 0)
    def rates(mask):
        r = ranks[mask]
        return {'queries': len(r), **{f'top_{k}': float(np.mean((r > 0) & (r <= k))) if len(r) else None for k in (1,5,10)}, 'mrr': float(np.mean(np.divide(1., r, out=np.zeros(len(r)), where=r>0))) if len(r) else None}
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['relative_path','document','expected_label','predicted_label','rank','supported'])
        writer.writerows((r['relative_path'],r['source_document'],lab,p,int(rank),bool(s)) for r,lab,p,rank,s in zip(rows,y,ranked[:,0],ranks,supported))
    per_label = {label: rates(y == label) for label in sorted(set(y))}
    return {'all_queries': rates(np.ones(len(y), dtype=bool)), 'supported_queries': rates(supported), 'unsupported_queries': int((~supported).sum()), 'macro_top_1_supported': float(np.mean([per_label[l]['top_1'] for l in sorted(set(y[supported]))])) if supported.any() else None, 'macro_f1_all': float(f1_score(y, ranked[:,0], average='macro', zero_division=0)), 'per_label': per_label}


def train(rows, vectors, output, seed):
    import joblib
    import sklearn
    import torch
    from sklearn.linear_model import SGDClassifier
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    refs = [r for r in rows if r['partition'] == 'reference']
    val = [r for r in rows if r['partition'] == 'validation']
    x, vx = features(refs, vectors), features(val, vectors)
    y, vy = [r['gardiner_label'] for r in refs], [r['gardiner_label'] for r in val]
    classes = sorted(set(y))
    require(len(classes) >= 2, 'At least two training classes required')
    model = SGDClassifier(loss='log_loss', max_iter=50, tol=None, random_state=seed, alpha=0.0001)
    print('Fitting classical logistic classifier', flush=True)
    model.fit(x, y)
    joblib.dump(model, output / 'logistic.joblib')
    results = {'protocol': 'fixed reference/validation partitions; no test evaluation', 'sklearn': sklearn.__version__, 'torch': str(torch.__version__), 'seed': seed, 'logistic': metrics(model.predict_proba(vx), vy, model.classes_, val, output / 'logistic_predictions.csv')}
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.use_deterministic_algorithms(True, warn_only=True)
    mapping = {label: i for i,label in enumerate(classes)}
    labels = torch.tensor([mapping[l] for l in y], dtype=torch.long)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), labels), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(.2), nn.Linear(256,len(classes))).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(15):
        net.train()
        loss_sum = 0.
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()*len(xb)
        history.append({'epoch': epoch+1, 'train_loss': loss_sum/len(x)})
        print(f'Neural classifier epoch {epoch+1}/15 loss={history[-1]["train_loss"]:.5f}', flush=True)
    net.eval()
    with torch.inference_mode():
        scores = np.concatenate([net(torch.from_numpy(vx[i:i+128]).to(device)).cpu().numpy() for i in range(0,len(vx),128)])
    torch.save({'state_dict': {k:v.cpu() for k,v in net.state_dict().items()}, 'classes': classes, 'input_dim': x.shape[1], 'hidden_dim': 256}, output / 'neural_head.pt')
    results['neural_head'] = metrics(scores, vy, classes, val, output / 'neural_predictions.csv')
    results['device'] = str(device)
    results['history'] = history
    results['configuration'] = {'features':'equal-weight L2-normalised concatenated RGB and shape embeddings','logistic': model.get_params(), 'neural': {'hidden_dim':256,'dropout':.2,'epochs':15,'batch_size':128,'optimizer':'AdamW','learning_rate':.001,'loss':'cross_entropy'}}
    write_json(output / 'validation_metrics.json', results)
    print(json.dumps({k: {m:v for m,v in results[k].items() if m != 'per_label'} for k in ('logistic','neural_head')}, indent=2))


def main():
    p = argparse.ArgumentParser(description='MMM MVP dataset audit and optional source-label classification baselines')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train', action='store_true')
    a = p.parse_args()
    require(not a.output.resolve().is_relative_to(a.source_root.resolve()) and not a.output.resolve().is_relative_to(a.cache.resolve()), 'Output must be outside source and cache')
    require(not a.output.exists(), 'Choose a new output directory')
    rows, vectors, report = audit(a.manifest, a.source_root, a.cache)
    a.output.mkdir(parents=True, exist_ok=False)
    report['created_utc'] = datetime.now(timezone.utc).isoformat()
    report['technical_audit_passed'] = True
    report['training_requested'] = a.train
    report['training_completed'] = False
    path = a.output / 'release.csv'
    with path.open('w', newline='', encoding='utf-8') as f:
        fields = list(rows[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report['release_sha256'] = sha(path)
    write_json(a.output / 'summary.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if a.train:
        train(rows, vectors, a.output, report['seed'])
        report['training_completed'] = True
        write_json(a.output / 'summary.json', report)
        write_json(a.output / 'output_hashes.json', {p.name:sha(p) for p in a.output.iterdir() if p.is_file()})


if __name__ == '__main__':
    main()
