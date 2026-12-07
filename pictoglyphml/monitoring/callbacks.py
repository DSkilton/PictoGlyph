from __future__ import annotations

import csv
import math
import os
from pathlib import Path

from .experiment import atomic_json
import subprocess
import time


class Callback:
    def on_event(self, run, record):
        pass

    def close(self):
        pass


class CSVLogger(Callback):
    def on_event(self, run, record):
        values = record.get('scalars', {})
        if record['event'] == 'evaluation_result':
            values = {f"{record['partition']}/{record['method']}/{k}": v for k, v in record['metrics'].items()}
        if not values:
            return
        path = run.directory / 'history.csv'
        new = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(['timestamp', 'event', 'step', 'metric', 'value'])
            for key, value in values.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    writer.writerow([record['timestamp'], record['event'], record.get('step', record['sequence']), key, value])


class TensorBoard(Callback):
    def __init__(self, writer_factory=None, log_root=None):
        if writer_factory is None:
            from torch.utils.tensorboard import SummaryWriter
            writer_factory = SummaryWriter
        self.factory = writer_factory
        self.log_root = log_root or os.environ.get("PICTOGLYPH_TENSORBOARD_ROOT")
        self.writer = None

    def on_event(self, run, record):
        if self.writer is None:
            directory = Path(self.log_root) / run.run_id if self.log_root else run.directory / 'tensorboard'
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(run.directory / 'tensorboard_location.json', {'path': str(directory.resolve()), 'run_id': run.run_id})
            self.writer = self.factory(log_dir=str(directory))
        values = record.get('scalars', {})
        if record['event'] == 'evaluation_result':
            values = {f"{record['partition']}/{record['method']}/{k}": v for k, v in record['metrics'].items()}
        for name, value in values.items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(name, value, record.get('step', record['sequence']))

    def model_graph(self, model, example_inputs):
        if self.writer is None:
            raise RuntimeError('Start the experiment before logging a graph')
        self.writer.add_graph(model, example_inputs)

    def histograms(self, model, step):
        if self.writer is None:
            raise RuntimeError('Start the experiment before logging histograms')
        for name, parameter in model.named_parameters():
            self.writer.add_histogram(f'parameters/{name}', parameter.detach().cpu(), step)
            if parameter.grad is not None:
                self.writer.add_histogram(f'gradients/{name}', parameter.grad.detach().cpu(), step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


class ResourceMonitor(Callback):
    def __init__(self, interval=10):
        self.interval = interval
        self.last = -float('inf')
        self.process = None
        try:
            import psutil
            self.process = psutil.Process()
            self.process.cpu_percent()
        except ImportError:
            pass

    def on_event(self, run, record):
        now = time.monotonic()
        if now - self.last < self.interval and record['event'] != 'run_finished':
            return
        self.last = now
        fields = ['timestamp', 'elapsed_seconds', 'process_cpu_percent', 'process_rss_bytes', 'gpu_index', 'gpu_util_percent', 'gpu_memory_used_mib', 'gpu_memory_total_mib', 'gpu_temperature_c', 'gpu_query_status']
        base = {'timestamp': record['timestamp'], 'elapsed_seconds': record['elapsed_seconds']}
        if self.process is not None:
            base.update(process_cpu_percent=self.process.cpu_percent(), process_rss_bytes=self.process.memory_info().rss)
        try:
            output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL, timeout=5)
            rows = [{**base, **dict(zip(fields[4:9], (v.strip() for v in line.split(',')))), 'gpu_query_status': 'OK'} for line in output.splitlines() if line.strip()]
            if not rows:
                rows = [{**base, 'gpu_query_status': 'NO_DEVICES'}]
        except (OSError, subprocess.SubprocessError):
            rows = [{**base, 'gpu_query_status': 'UNAVAILABLE'}]
        path = run.directory / 'resource_metrics.csv'
        new = not path.exists()
        with path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if new:
                writer.writeheader()
            writer.writerows(rows)


def make_callbacks(tensorboard=False, resource_interval=10):
    callbacks = [CSVLogger(), ResourceMonitor(resource_interval)]
    if tensorboard:
        callbacks.append(TensorBoard())
    return callbacks
