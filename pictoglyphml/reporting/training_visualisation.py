"""Export training curves and resource usage from the existing monitoring callbacks."""

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from pictoglyphml.experiments.visualisation_charts import FigureCollection


def read_rows(path):
    """Read a fixed snapshot of a monitoring CSV."""
    data = path.read_bytes()
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')))), hashlib.sha256(data).hexdigest()


def run(source, output):
    """Plot logged metrics from a completed training run without opening model files."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use a new output directory outside the source run')
    rows, history_hash = read_rows(source/'history.csv')
    inputs = {'history.csv':history_hash}
    history = defaultdict(list)
    for row in rows:
        if row['event'] != 'epoch_end':
            continue
        step, value = int(row['step']), float(row['value'])
        if not math.isfinite(value):
            raise ValueError('Non-finite epoch metric')
        history[row['metric']].append((step,value))
    for name, points in history.items():
        if any(b[0]<=a[0] for a,b in zip(points,points[1:])):
            raise ValueError(f'Duplicate or unordered epoch for {name}; select one uninterrupted history')
    resources = defaultdict(list)
    if (source/'resource_metrics.csv').is_file():
        rows, inputs['resource_metrics.csv'] = read_rows(source/'resource_metrics.csv')
        cpu_seen = set()
        for row in rows:
            elapsed = float(row['elapsed_seconds'])
            if not math.isfinite(elapsed):
                raise ValueError('Invalid elapsed time')
            if elapsed not in cpu_seen:
                for field in ('process_cpu_percent','process_rss_bytes'):
                    if row.get(field):
                        value = float(row[field])
                        if math.isfinite(value):
                            resources[field].append((elapsed,value/(1024**3) if field.endswith('bytes') else value))
                cpu_seen.add(elapsed)
            if row.get('gpu_query_status')=='OK':
                for field in ('gpu_util_percent','gpu_memory_used_mib','gpu_temperature_c'):
                    try:
                        value = float(row[field])
                    except (KeyError,ValueError):
                        continue
                    if math.isfinite(value):
                        resources[f'GPU {row["gpu_index"]} {field}'].append((elapsed,value))
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.training-figures-',dir=output.parent))
    try:
        charts = FigureCollection(temp)
        groups = defaultdict(dict)
        for metric, points in history.items():
            family = metric.removeprefix('train_').removeprefix('val_')
            if metric.startswith('lr/'):
                family = 'learning_rate'
            groups[family][metric] = tuple(map(list,zip(*points)))
        for i,(family,series) in enumerate(sorted(groups.items())):
            charts.lines(f'epoch_metric_{i:03d}',family.replace('_',' ').title(),series,'Epoch',family.replace('_',' '), 'Logged values only; no smoothing.')
        for i,(name,points) in enumerate(sorted(resources.items())):
            charts.lines(f'resource_{i:03d}',name.replace('_',' '),{name:tuple(map(list,zip(*points)))},'Elapsed seconds','GiB' if name.endswith('bytes') else name.replace('_',' '), 'Process CPU percentage can exceed 100% on multiple cores. Resource samples are event-driven.')
        if not charts.figures:
            raise ValueError('No epoch or resource metrics available')
        charts.write_report('Training and resource visualisation',['Use only completed monitoring runs. Existing TensorBoard logs remain separate. No smoothing or model training performed.'])
        summary = dict(version='1.0.0',experiment='TRAINING_VISUALISATION',created_utc=datetime.now(timezone.utc).isoformat(),source_directory=str(source),input_hashes=inputs,code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).resolve().parents[1] / 'experiments/visualisation_charts.py')},libraries={p:version(p) for p in ('matplotlib','numpy','seaborn','plotly')},figures=charts.figures,output_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(temp.iterdir()) if p.is_file()})
        (temp/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
        return summary
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def main():
    parser = argparse.ArgumentParser(description='Export figures from completed training monitoring logs.')
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    try:
        summary = run(args.source,args.output)
    except (ValueError,OSError,KeyError) as exc:
        parser.exit(1,f'{exc}\n')
    print(f'Generated {len(summary["figures"])} figures in {args.output}')


if __name__=='__main__':
    main()
