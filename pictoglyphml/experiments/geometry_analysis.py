"""Share validated geometry, training-only scaling and figure exports."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pictoglyphml.experiments import feature_analysis as features
from pictoglyphml.experiments import curriculum_difficulty_analysis as curriculum
from pictoglyphml.experiments import dataset_balance_analysis as balance
from pictoglyphml.experiments.visualisation_charts import FigureCollection
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def load(spatial, partitions):
    """Read and verify the frozen geometry and provisional image grouping."""
    upstream, lines, groups, spatial_hashes = curriculum.load_inputs(Path(spatial))
    plan, partition_hashes = balance.read_partitions(Path(partitions), lines, groups, spatial_hashes, upstream['input_hashes'])
    return lines, groups, plan, dict(spatial=spatial_hashes, partitions=partition_hashes)


def rows_for(lines, groups, plan, level, train_only=True):
    """Select rows without altering original identities or membership."""
    result = []
    for key, line in sorted(lines.items()):
        partition = plan[key]['partition']
        if train_only and partition != 'train':
            continue
        rows = [line] if level == 'line' else sorted(groups[key], key=lambda r:r['annotation_id'])
        result.extend({**r, 'partition':partition} for r in rows)
    return result


def standardise(values, fields):
    """Keep complete rows and remove constant columns before scaling."""
    mask = np.isfinite(values).all(axis=1)
    complete = values[mask]
    if len(complete) < 3:
        raise ValueError('Need at least three complete training observations')
    active = np.ptp(complete, axis=0) > 0
    if not active.any():
        raise ValueError('All complete training features are constant')
    means, scales = complete[:,active].mean(axis=0), complete[:,active].std(axis=0, ddof=1)
    z = (complete[:,active] - means) / scales
    return z, mask, [field for field, keep in zip(fields, active) if keep], means, scales


def training_matrix(lines, groups, plan, level):
    """Use the same predeclared numerical features as the VIF analysis."""
    rows = rows_for(lines, groups, plan, level)
    fields = features.VIF_FIELDS[level]
    z, mask, active, means, scales = standardise(features.matrix(rows, fields), fields)
    return rows, z, mask, active, means, scales


def pca(z):
    """Compute PCA by SVD with a consistent component sign convention."""
    _, singular, vectors = np.linalg.svd(z, full_matrices=False)
    for row in vectors:
        if row[np.argmax(abs(row))] < 0:
            row *= -1
    eigen = singular**2 / (len(z)-1)
    return z @ vectors.T, vectors, eigen, eigen / eigen.sum()


def identity(row, level):
    """Keep an explicit source reference in every exported score."""
    return {'row_id':row['annotation_id'] if level=='sign' else row['line_id'], 'line_id':row['line_id'], 'image_sha256':row['image_sha256'], 'difficulty':row['difficulty'], 'partition':row['partition']}


def write_csv(path, rows, fields):
    """Export an explicit schema even when no rows are available."""
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def output_directory(output, inputs):
    """Publish new evidence only after all calculations and figures succeed."""
    output = Path(output).resolve()
    if any(output.is_relative_to(Path(p).resolve()) for p in inputs):
        raise ValueError('Output must be outside input directories')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        yield staging
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def finish(output, charts, experiment, hashes, notes, details, module):
    """Save interactive reports and independent input/output provenance."""
    charts.write_report(experiment.replace('_',' ').title(), notes)
    modules = [Path(module),Path(__file__),Path(features.__file__),Path(curriculum.__file__),Path(balance.__file__),Path(balance.partitioning.__file__),Path(features.profiler.__file__),Path(features.reporting.__file__)]
    modules.append(Path(__file__).with_name('visualisation_charts.py'))
    summary = dict(version='1.0.0',experiment=experiment,created_utc=datetime.now(timezone.utc).isoformat(),input_hashes=hashes,code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in modules},libraries={name:version(name) for name in ('numpy','matplotlib','seaborn','plotly','scikit-learn')},trainingDataApproved=False,databaseImportApproved=False,limitations=notes,details=details,figures=charts.figures,output_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir()) if p.is_file()})
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    return summary


def scatter_groups(charts, name, title, points, labels, xlabel, ylabel, note):
    """Colour observations by a recorded descriptive category."""
    fig, ax = plt.subplots(figsize=(9,6), layout='constrained')
    graph = go.Figure()
    labels = np.asarray(labels)
    for label in sorted(set(labels)):
        part = points[labels == label]
        ax.scatter(part[:,0],part[:,1],s=9,alpha=.45,label=str(label))
        graph.add_scattergl(x=part[:,0].tolist(),y=part[:,1].tolist(),mode='markers',name=str(label),marker=dict(size=5,opacity=.5))
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    if len(set(labels)) <= 12:
        ax.legend()
    graph.update_layout(xaxis_title=xlabel,yaxis_title=ylabel)
    charts.save(name,title,fig,graph,note)


def cli(run, name):
    """Use consistent input arguments for geometry experiments."""
    parser = argparse.ArgumentParser(description=name)
    parser.add_argument('--spatial', type=Path, default=curriculum.EXPERIMENTS/'e05b-spatial-complexity-v1')
    parser.add_argument('--partitions', type=Path, default=curriculum.EXPERIMENTS/'e06a-dataset-partitioning-v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.spatial,args.partitions,args.output),indent=2,allow_nan=False))
