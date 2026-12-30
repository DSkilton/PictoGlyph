from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from pictoglyphml.configuration.learning import DEFAULT_CPU_THREADS, RETRIEVAL_BATCH_SIZE


def metrics(truth, predicted):
    scores = precision_recall_fscore_support(truth, predicted, labels=np.unique(truth), average='macro', zero_division=0)
    return {'accuracy': accuracy_score(truth, predicted), 'precision': scores[0], 'recall': scores[1], 'f1': scores[2]}


def compare_forests(truth, image, combined, groups, seed):
    delta = (combined == truth).astype(int) - (image == truth).astype(int)
    names, index = np.unique(groups, return_inverse=True)
    result = {
        'accuracy_delta': float(delta.mean()),
        'gained': int((delta > 0).sum()),
        'lost': int((delta < 0).sum()),
        'unchanged_correctness': int((delta == 0).sum()),
        'groups': len(names),
        'group_bootstrap_95': None,
    }
    if len(names) > 1:
        rng = np.random.default_rng(seed)
        total, count = np.bincount(index, weights=delta), np.bincount(index)
        draws = []
        for _ in range(1000):
            sample = rng.integers(len(names), size=len(names))
            draws.append(total[sample].sum() / count[sample].sum())
        result['group_bootstrap_95'] = np.quantile(draws, [.025, .975]).tolist()
    return result


def evaluate(train, validation, images, context, seed):
    labels = np.array([r['label'] for r in train])
    truth = np.array([r['label'] for r in validation])
    supported = np.isin(truth, labels)
    forest = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    classifiers = {
        'knn': KNeighborsClassifier(n_neighbors=min(3, len(train)), metric='cosine', weights='distance', n_jobs=1),
        'svc': SVC(kernel='rbf', gamma='scale', random_state=seed),
        'forest': forest,
    }
    if context is not None:
        classifiers['forest_context'] = clone(forest)
    models, predictions = {}, {}
    with threadpool_limits(limits=DEFAULT_CPU_THREADS):
        for name, model in classifiers.items():
            x = np.hstack([images, context]) if name == 'forest_context' else images
            model.fit(x[:len(train)], labels)
            batches = range(len(train), len(x), RETRIEVAL_BATCH_SIZE)
            predicted = np.concatenate([model.predict(x[i:i + RETRIEVAL_BATCH_SIZE]) for i in batches])
            predictions[name] = predicted
            models[name] = {'classifier': type(model).__name__, 'parameters': model.get_params(), 'features': x.shape[1],
                            'metrics': metrics(truth, predicted)}
    report = {
        'target': {'field': 'label', 'meaning': train[0].get('label_kind', '').strip() or 'class defined by the release',
                   'accuracy': 'Fraction of validation images whose predicted class exactly matches the reviewed or supplied label.'},
        'train': len(train), 'validation': len(validation), 'supported': int(supported.sum()),
        'train_classes': len(set(labels)), 'validation_classes': len(set(truth)),
        'averaging': 'Macro over validation truth classes, undefined scores count as zero. Accuracy includes all rows.',
        'seed': seed, 'test_evaluated': False, 'models': models,
    }
    if context is not None:
        groups = [r['group'] for r in validation]
        report['context_vs_image'] = compare_forests(truth, predictions['forest'], predictions['forest_context'], groups, seed)
    details = []
    for i, row in enumerate(validation):
        item = {'id': row['id'], 'group': row['group'], 'label': row['label'], 'supported': bool(supported[i])}
        details.append({**item, **{name: pred[i] for name, pred in predictions.items()}})
    return report, details
