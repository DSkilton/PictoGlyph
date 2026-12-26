import json
import os
import subprocess
import shutil
import signal
import sqlite3
from contextlib import closing
from .integrity import digest
from .models import JobStatus, SUCCESS

class TrainingWorker:
    def __init__(self, configuration):
        self.configuration = configuration

    def prepare(self, job, output):
        if output.exists():
            raise ValueError('Output already exists; refusing to overwrite a prior run')
        self.configuration.logs.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        log = self.configuration.logs / (job.id + '.log')
        if log.exists():
            raise ValueError('Training log already exists')
        if shutil.disk_usage(self.configuration.root).free < 10 * 1024 ** 3:
            raise ValueError('Less than 10 GiB free on research storage')
        return log

    def execute(self, command, output, log, descriptors, embedding_minutes=None):
        env = dict(os.environ, PG_DEEP_LEARNING_OUTPUT_ROOT=str(self.configuration.root), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
        detail = {'output': str(output), 'log': str(log)}
        process = None
        try:
            if embedding_minutes is not None:
                lock_stat = (self.configuration.root / "experiments/eligible-embeddings.lock").stat()
                fd = next(fd for fd in descriptors if os.path.samestat(os.fstat(fd), lock_stat))
                env["PICTOGLYPH_EMBEDDING_LOCK_FD"] = str(fd)
            with log.open('x', encoding='utf-8') as stream:
                process = subprocess.Popen(command, cwd=self.configuration.repository, env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=descriptors, start_new_session=True)
                code = process.wait(timeout=(embedding_minutes + 2) * 60 if embedding_minutes is not None else None)
            if embedding_minutes is not None:
                report = json.loads((output / "summary.json").read_text()) if (output / "summary.json").is_file() else {}
                valid = code == 0 and report.get("training_approved") is False and report.get("status") in {"EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS", "NO_ELIGIBLE_IMAGES", "SLICE_EXPIRED_BEFORE_INFERENCE"} and type(report.get("records")) is int and report["records"] >= 0
                if valid and report["status"] == "EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS":
                    with closing(sqlite3.connect((output / "queue.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
                        valid = db.execute("SELECT COUNT(*) FROM records").fetchone()[0] == report["records"] and db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
                elif valid:
                    valid = report["records"] == 0
                return (JobStatus.COMPLETED if valid else JobStatus.FAILED), dict(detail, exit_code=code, embedding_report=report)
            report = json.loads((output / 'status.json').read_text()) if (output / 'status.json').is_file() else {}
            status = report.get('status')
            best = output / 'best.pt'
            if code != 0 or status not in SUCCESS or not best.is_file() or best.stat().st_size == 0 or report.get('test_evaluated') is not False:
                status = JobStatus.INTERRUPTED if status == 'INTERRUPTED' else JobStatus.FAILED
            detail.update(exit_code=code, trainer_report=report, best_checkpoint_sha256=digest(best) if best.is_file() else None)
            return JobStatus(status), detail
        except KeyboardInterrupt:
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            return JobStatus.INTERRUPTED, dict(detail, message='Inspect trainer checkpoint before retrying')
        except Exception as exc:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            return JobStatus.FAILED, dict(detail, error=str(exc))
