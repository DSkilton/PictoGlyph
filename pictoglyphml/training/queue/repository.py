import json
import re
import sqlite3
from contextlib import contextmanager
from typing import Protocol
from .integrity import now, serial
from .plans import PLAN
from .models import Job, JobStatus, SUCCESS

class JobRepository(Protocol):
    def ready_jobs(self) -> list[Job]: ...
    def claim(self, job: Job, detail: dict) -> bool: ...
    def finish(self, job_id: str, status: JobStatus, detail: dict) -> None: ...
    def has_running(self) -> bool: ...

class SQLiteJobRepository:
    def __init__(self, configuration):
        configuration.initialise()
        self.db = configuration.database
        with self.connect() as con:
            con.executescript('''CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, title TEXT NOT NULL, priority INTEGER NOT NULL, instruction TEXT NOT NULL, trainer TEXT, dependencies TEXT NOT NULL, parameters TEXT NOT NULL, status TEXT NOT NULL, approval TEXT, created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), timestamp TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL);''')
    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.db, timeout=30)
        con.row_factory = sqlite3.Row
        con.execute('PRAGMA foreign_keys=ON')
        try:
            with con:
                yield con
        finally:
            con.close()
    @staticmethod
    def event(con, job_id, status, detail):
        con.execute('INSERT INTO events(job_id,timestamp,status,detail) VALUES(?,?,?,?)', (job_id, now(), status, serial(detail)))
    def seed(self):
        added = 0
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            for order, (job_id, title, instruction, trainer, dependencies, parameters) in enumerate(PLAN, 1):
                row = con.execute('INSERT OR IGNORE INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?)', (job_id,title,order*10,instruction,trainer,serial(dependencies),serial(parameters),'PLANNED',None,now()))
                if row.rowcount:
                    self.event(con,job_id,'PLANNED',{'instruction':instruction})
                    added += 1
        return added
    def add(self, job_id, title, instruction, priority, trainer=None, dependencies=(), parameters=None):
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}', job_id) or not title.strip() or not instruction.strip() or priority < 0:
            raise ValueError('Invalid job identifier, title, instruction or priority')
        parameters = parameters or {}
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            known = {row[0] for row in con.execute('SELECT id FROM jobs')}
            if len(set(dependencies)) != len(dependencies) or not set(dependencies) <= known or job_id in dependencies:
                raise ValueError('Dependencies must be distinct existing job IDs')
            con.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?)', (job_id, title, priority, instruction, trainer, serial(list(dependencies)), serial(parameters), 'PLANNED', None, now()))
            self.event(con, job_id, 'PLANNED', {'instruction': instruction, 'trainer': trainer, 'dependencies': list(dependencies), 'parameters': parameters})
    def list(self):
        with self.connect() as con:
            return [dict(row) for row in con.execute("SELECT id,title,priority,status,trainer,dependencies FROM jobs ORDER BY CASE WHEN trainer='embedding' THEN 1 ELSE 0 END,priority,created,id")]
    def show(self, job_id):
        with self.connect() as con:
            row = con.execute('SELECT * FROM jobs WHERE id=?',(job_id,)).fetchone()
            if row is None:
                raise ValueError('Unknown job')
            result = dict(row)
            for key in ('dependencies','parameters','approval'):
                if result[key] is not None:
                    result[key] = json.loads(result[key])
            result['events'] = [dict(event,detail=json.loads(event['detail'])) for event in con.execute('SELECT * FROM events WHERE job_id=? ORDER BY seq',(job_id,))]
            return result

    def get(self, job_id):
        with self.connect() as con:
            row = con.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
            if row is None:
                raise ValueError('Unknown job')
            return Job.from_row(row)

    def approve(self, job, approval):
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            current = con.execute('SELECT * FROM jobs WHERE id=?', (job.id,)).fetchone()
            if current is None or Job.from_row(current) != job or job.status != JobStatus.PLANNED:
                raise ValueError('Job changed or is not PLANNED')
            con.execute('UPDATE jobs SET status=?,approval=? WHERE id=?', ('READY', serial(approval), job.id))
            self.event(con, job.id, 'READY', approval)

    def ready_jobs(self):
        with self.connect() as con:
            states = dict(con.execute('SELECT id,status FROM jobs'))
            return [Job.from_row(row) for row in con.execute("SELECT * FROM jobs WHERE status='READY' ORDER BY CASE WHEN trainer='embedding' THEN 1 ELSE 0 END,priority,created,id") if all(states.get(dep) in SUCCESS for dep in json.loads(row['dependencies']))]

    def has_running(self):
        with self.connect() as con:
            return con.execute("SELECT 1 FROM jobs WHERE status='RUNNING'").fetchone() is not None

    def claim(self, job, detail):
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            if con.execute("SELECT 1 FROM jobs WHERE status='RUNNING'").fetchone():
                return False
            row = con.execute('SELECT * FROM jobs WHERE id=?', (job.id,)).fetchone()
            if row is None or Job.from_row(row) != job or job.status != JobStatus.READY:
                return False
            states = dict(con.execute('SELECT id,status FROM jobs'))
            if not all(states.get(dep) in SUCCESS for dep in job.dependencies):
                return False
            if job.trainer == "embedding" and any(all(states.get(dep) in SUCCESS for dep in json.loads(candidate[0])) for candidate in con.execute("SELECT dependencies FROM jobs WHERE status='READY' AND (trainer IS NULL OR trainer!='embedding')")):
                return False
            con.execute("UPDATE jobs SET status='RUNNING' WHERE id=?", (job.id,))
            self.event(con, job.id, 'RUNNING', detail)
            return True

    def finish(self, job_id, status, detail):
        if status not in SUCCESS | {JobStatus.FAILED, JobStatus.INTERRUPTED}:
            raise ValueError('Invalid terminal status')
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            result = con.execute("UPDATE jobs SET status=? WHERE id=? AND status='RUNNING'", (status, job_id))
            if result.rowcount != 1:
                raise ValueError('Job not RUNNING')
            self.event(con, job_id, status, detail)

    def cancel(self, job_id, reason):
        if not reason.strip():
            raise ValueError('Reason required')
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            result = con.execute("UPDATE jobs SET status='CANCELLED' WHERE id=? AND status IN ('PLANNED','READY')", (job_id,))
            if result.rowcount != 1:
                raise ValueError('Only PLANNED or READY jobs can be cancelled')
            self.event(con, job_id, 'CANCELLED', {'reason': reason})

    def reset_approval(self, job_id, reason):
        if not reason.strip():
            raise ValueError('Reason required')
        with self.connect() as con:
            con.execute('BEGIN IMMEDIATE')
            result = con.execute("UPDATE jobs SET status='PLANNED',approval=NULL WHERE id=? AND status='READY'", (job_id,))
            if result.rowcount != 1:
                raise ValueError('Only READY jobs can be returned to PLANNED')
            self.event(con, job_id, 'PLANNED', {'reason': reason})
