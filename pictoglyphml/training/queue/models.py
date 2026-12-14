from enum import StrEnum
from dataclasses import dataclass
from typing import Any

class JobStatus(StrEnum):
    PLANNED = 'PLANNED'
    READY = 'READY'
    RUNNING = 'RUNNING'
    COMPLETED = 'COMPLETED'
    EARLY_STOPPED = 'EARLY_STOPPED'
    FAILED = 'FAILED'
    INTERRUPTED = 'INTERRUPTED'
    CANCELLED = 'CANCELLED'

SUCCESS = {JobStatus.COMPLETED, JobStatus.EARLY_STOPPED}

@dataclass(frozen=True)
class Job:
    id: str
    title: str
    priority: int
    instruction: str
    trainer: str | None
    dependencies: tuple[str, ...]
    parameters: dict[str, Any]
    status: JobStatus
    approval: dict[str, Any] | None
    created: str

    @classmethod
    def from_row(cls, row):
        import json
        return cls(row['id'], row['title'], row['priority'], row['instruction'], row['trainer'], tuple(json.loads(row['dependencies'])), json.loads(row['parameters']), JobStatus(row['status']), json.loads(row['approval']) if row['approval'] else None, row['created'])
