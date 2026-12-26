from .embedding_workload import EMBEDDING, EmbeddingWorkload
from .resource_manager import ResourceBusy

class TrainingScheduler:
    def __init__(self, repository, registry, validator, resources, worker):
        self.repository = repository
        self.registry = registry
        self.validator = validator
        self.resources = resources
        self.worker = worker

    def run_next(self, include_p1=False):
        def eligible():
            return [job for job in self.repository.ready_jobs() if include_p1 or job.trainer != EMBEDDING]
        if self.repository.has_running():
            return {'status': 'REVIEW_REQUIRED', 'message': 'A previous run is marked RUNNING; inspect process and logs before recovery.'}
        if not eligible():
            return {'status': 'NO_READY_JOB'}
        try:
            with self.resources.acquire() as descriptors:
                if self.repository.has_running():
                    return {'status': 'REVIEW_REQUIRED'}
                jobs = eligible()
                if not jobs:
                    return {'status': 'NO_READY_JOB'}
                job = jobs[0]
                embedding = job.trainer == EMBEDDING
                if embedding:
                    workload = EmbeddingWorkload(self.worker.configuration)
                    workload.verify(job)
                    command, output = workload.command(job)
                else:
                    self.validator.verify(job)
                    command, output = self.registry.command(job)
                log = self.worker.prepare(job, output)
                if not self.repository.claim(job, {'command': command, 'output': str(output), 'log': str(log)}):
                    return {'status': 'REVIEW_REQUIRED', 'message': 'Queue changed during selection'}
                print(f'Starting {job.id}; log: {log}', flush=True)
                status, detail = self.worker.execute(command, output, log, descriptors, embedding_minutes=job.parameters["minutes"]) if embedding else self.worker.execute(command, output, log, descriptors)
                self.repository.finish(job.id, status, detail)
                return {'job': job.id, 'status': status, **detail}
        except ResourceBusy as exc:
            return {'status': 'GPU_LOCK_BUSY', 'message': str(exc)}
