"""Visualise queue history and benchmark isolated CPU work."""
import argparse
import csv
import hashlib
import json
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import plotly.graph_objects as go
from pictoglyphml.experiments.visualisation_charts import FigureCollection
from pictoglyphml.experiments.experiment_queue import DEFAULT_STATE


def cpu_work(iterations):
    """Run a fixed deterministic CPU workload without touching research data."""
    value = 0
    for i in range(iterations):
        value = (value * 1664525 + i + 1013904223) & 0xffffffff
    return value


def benchmark(count, iterations, workers):
    """Measure identical independent tasks under different process counts."""
    if not 1 <= count <= 64 or not 1 <= iterations <= 10_000_000 or any(not 1 <= n <= 16 for n in workers):
        raise ValueError('Benchmark settings outside supported range')
    rows = []
    reference = cpu_work(iterations)
    for n in workers:
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(cpu_work, [iterations] * count))
        elapsed = time.perf_counter() - start
        if results != [reference] * count:
            raise ValueError('Benchmark result mismatch')
        rows.append({'workers': n, 'tasks': count, 'iterations_per_task': iterations, 'seconds': elapsed, 'tasks_per_second': count / elapsed})
    return rows


def history(state):
    """Read existing queue history without modifying the database."""
    path = (Path(state) / 'queue.sqlite3').resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute('SELECT id, kind, status, directory, started_at, finished_at FROM jobs ORDER BY sequence')]


def write_csv(path, rows, fields):
    """Save the observations underlying each figure."""
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(state, output, do_benchmark=False, workers=(1, 2, 4), count=12, iterations=1000000):
    """Produce a separate report of completed jobs and optional synthetic timings."""
    state, output = Path(state).resolve(), Path(output).resolve()
    if output.is_relative_to(state) or output.exists():
        raise ValueError('Choose a new output directory outside queue state')
    rows = history(state)
    completed = [r for r in rows if r['started_at'] and r['finished_at']]
    output.mkdir(parents=True)
    charts = FigureCollection(output)
    times = []
    samples = []
    for row in completed:
        start, finish = [datetime.fromisoformat(row[k]) for k in ('started_at', 'finished_at')]
        seconds = (finish-start).total_seconds()
        times.append({**row, 'seconds': seconds})
        path = Path(row['directory']) / 'resource_usage.csv'
        if path.is_file():
            with path.open(newline='', encoding='utf-8') as stream:
                samples.extend({'job_id':row['id'], **r} for r in csv.DictReader(stream))
    if times:
        origin = min(datetime.fromisoformat(r['started_at']) for r in times)
        fig, ax = plt.subplots(figsize=(10, max(4, len(times)*.27)), layout='constrained')
        graph = go.Figure()
        labels = []
        for i, row in enumerate(times):
            label = f'{row["kind"]} {row["id"][:8]}'
            labels.append(label)
            offset = (datetime.fromisoformat(row['started_at'])-origin).total_seconds()
            ax.barh(i, row['seconds'], left=offset)
            graph.add_bar(y=[label], x=[row['seconds']], base=[offset], orientation='h', name=row['status'], showlegend=False)
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel='Seconds since first start', title='Completed job timeline')
        ax.invert_yaxis()
        graph.update_layout(xaxis_title='Seconds since first start', yaxis_autorange='reversed')
        charts.save('job_timeline', 'Completed job timeline', fig, graph, 'Wall-clock intervals; gaps and overlapping jobs are retained.')
        charts.bars('job_durations', 'Job execution durations', labels, {'Seconds':[r['seconds'] for r in times]}, 'Seconds', 'Includes rendering where applicable.')
    for metric, scale, label in [('rss_bytes', 1024**2, 'Sampled process-tree RSS (MiB)'), ('cpu_seconds', 1, 'Sampled CPU seconds within stage')]:
        series = {}
        for job in completed:
            selected = [r for r in samples if r['job_id']==job['id'] and r[metric] and r['status']=='OK']
            for stage in sorted({r['stage'] for r in selected}):
                group = [r for r in selected if r['stage']==stage]
                series[f'{job["id"][:8]} {stage}'] = ([float(r['elapsed_seconds']) for r in group], [float(r[metric])/scale for r in group])
        if series:
            charts.lines(metric, label, series, 'Seconds since job start', label, 'RSS sums may double-count shared pages; sampling can miss peaks. CPU time resets for each stage.')
    results = benchmark(count, iterations, workers) if do_benchmark else []
    if results:
        charts.bars('benchmark', 'Synthetic CPU benchmark', [str(r['workers']) for r in results], {'Wall seconds':[r['seconds'] for r in results]}, 'Seconds', 'Includes process startup; not a benchmark of real image preparation or GPU training.', xlabel='Processes')
    write_csv(output/'job_durations.csv', times, ['id','kind','status','directory','started_at','finished_at','seconds'])
    write_csv(output/'resource_samples.csv', samples, ['job_id','timestamp','elapsed_seconds','stage','pid','rss_bytes','cpu_seconds','status'])
    write_csv(output/'benchmark.csv', results, ['workers','tasks','iterations_per_task','seconds','tasks_per_second'])
    charts.write_report('Experiment performance', ['Only terminal jobs with recorded start and finish are shown. Older jobs may lack resource samples.', 'CPU benchmark is synthetic and optional; do not interpret it as research throughput.'])
    summary = {'completed_jobs':len(times),'resource_samples':len(samples),'benchmark':results,'output_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}}
    (output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    """Create performance reports from the local queue."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=DEFAULT_STATE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--workers', type=int, nargs='+', default=[1,2,4])
    parser.add_argument('--tasks', type=int, default=12)
    parser.add_argument('--iterations', type=int, default=1000000)
    args = parser.parse_args()
    print(json.dumps(run(args.state, args.output, args.benchmark, args.workers, args.tasks, args.iterations), indent=2))


if __name__ == '__main__':
    main()
