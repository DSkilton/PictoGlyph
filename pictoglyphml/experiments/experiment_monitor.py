"""Sample child process resource usage without changing experiment results."""

import csv
import time
from datetime import datetime, timezone


class ProcessMonitor:
    """Record approximate process-tree RSS and cumulative CPU time."""

    def __init__(self, directory, interval=1):
        self.path = directory / 'resource_usage.csv'
        self.interval = interval
        self.start = time.monotonic()
        self.last = -float('inf')
        try:
            import psutil
        except ImportError:
            psutil = None
        self.psutil = psutil

    def sample(self, process, stage):
        """Write a sample, leaving unavailable measurements blank."""
        now = time.monotonic()
        if now - self.last < self.interval:
            return
        self.last = now
        rss = cpu = ''
        status = 'UNAVAILABLE'
        if self.psutil is not None:
            try:
                root = self.psutil.Process(process.pid)
                rss = cpu = 0
                for child in [root, *root.children(recursive=True)]:
                    try:
                        rss += child.memory_info().rss
                        times = child.cpu_times()
                        cpu += times.user + times.system
                    except self.psutil.Error:
                        status = 'PARTIAL'
                if status != 'PARTIAL':
                    status = 'OK'
            except self.psutil.Error:
                rss = cpu = ''
        new = not self.path.exists()
        with self.path.open('a', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(['timestamp', 'elapsed_seconds', 'stage', 'pid', 'rss_bytes', 'cpu_seconds', 'status'])
            writer.writerow([datetime.now(timezone.utc).isoformat(), round(now-self.start, 3), stage, process.pid, rss, cpu, status])
