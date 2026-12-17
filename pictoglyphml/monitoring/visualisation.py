from __future__ import annotations

from pictoglyphml.analysis.umap_policy import legacy_umap

import csv
from collections import Counter, defaultdict


def confusion_report(predictions, directory, method, run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pairs = Counter((row['query_label'], row['predicted_label']) for row in predictions)
    path = directory / f'{method}_confusion.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['expected', 'predicted', 'count'])
        writer.writerows((a, b, count) for (a, b), count in sorted(pairs.items()))
    run.record_artifact(path, f'{method}_confusion_counts')
    import numpy as np
    labels = sorted({label for pair in pairs for label in pair})
    positions = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for (expected, predicted), count in pairs.items():
        matrix[positions[expected], positions[predicted]] = count
    fig, ax = plt.subplots(figsize=(10, 9))
    plot = ax.imshow(np.log1p(matrix), cmap='Blues', interpolation='nearest')
    fig.colorbar(plot, ax=ax, label='log(1 + count)')
    if len(labels) <= 40:
        ax.set_xticks(range(len(labels)), labels, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted label (sorted index)')
    ax.set_ylabel('Expected label (sorted index)')
    ax.set_title(f'{method}: confusion matrix')
    fig.tight_layout()
    matrix_path = directory / f'{method}_confusion_matrix.png'
    fig.savefig(matrix_path, dpi=150)
    plt.close(fig)
    run.record_artifact(matrix_path, f'{method}_confusion_matrix')
    errors = sorted(((count, a, b) for (a, b), count in pairs.items() if a != b), reverse=True)[:20]
    if errors:
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh([f'{a} → {b}' for _, a, b in errors][::-1], [count for count, _, _ in errors][::-1])
        ax.set_xlabel('Queries')
        ax.set_title(f'{method}: most frequent incorrect top matches')
        fig.tight_layout()
        path = directory / f'{method}_confusion.png'
        fig.savefig(path, dpi=150)
        plt.close(fig)
        run.record_artifact(path, f'{method}_confusion_plot')


def run_projections_for_vectors(vectors, rows, directory, method, run, seed=17, limit=2000):
    import numpy as np
    import plotly.express as px
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    groups = defaultdict(list)
    rng = np.random.default_rng(seed)
    for i, row in enumerate(rows):
        groups[row['gardiner_label']].append(i)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    rng.shuffle(order)
    indices = []
    while len(indices) < min(limit, len(rows)):
        for label in order:
            if groups[label] and len(indices) < limit:
                indices.append(groups[label].pop())
    data = vectors[indices]
    labels = [rows[i]['gardiner_label'] for i in indices]
    if len(indices) < 4 or data.shape[1] < 2:
        run.event('projection_skipped', method=method, reason='insufficient samples or features')
        return
    selected = directory / f'{method}_projection_sample.csv'
    with selected.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['relative_path', 'gardiner_label', 'style', 'source_document', 'partition', 'sha256'], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows[i] for i in indices)
    run.record_artifact(selected, f'{method}_projection_sample')
    projections = {'pca': lambda: PCA(n_components=2, random_state=seed).fit_transform(data), 'tsne': lambda: TSNE(n_components=2, perplexity=min(30, len(data)-1), random_state=seed).fit_transform(data)}
    try:
        import umap
        projections['umap'] = lambda: legacy_umap(umap.UMAP, n_components=2, n_neighbors=min(15, len(data)-1), random_state=seed).fit_transform(data)
    except ImportError:
        run.event('projection_skipped', method=method, projection='umap', reason='umap-learn unavailable')
    if 3 <= len(set(labels)) < len(labels):
        projections['lda'] = lambda: LinearDiscriminantAnalysis(n_components=2).fit_transform(data, labels)
    for name, project in projections.items():
        try:
            xy = project()
            fig = px.scatter(x=xy[:, 0], y=xy[:, 1], color=labels, hover_data={'style': [rows[i]['style'] for i in indices], 'document': [rows[i]['source_document'] for i in indices], 'path': [rows[i]['relative_path'] for i in indices]}, title=f'{method} {name.upper()} (exploratory reference sample)')
            path = directory / f'{method}_{name}.html'
            fig.write_html(path, include_plotlyjs=True)
            run.record_artifact(path, f'{method}_{name}')
        except Exception as exc:
            run.event('projection_failed', method=method, projection=name, error=f'{type(exc).__name__}: {exc}')
