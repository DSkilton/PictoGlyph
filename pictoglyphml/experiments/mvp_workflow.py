"""Coordinate existing MVP stages without retraining or replacing frozen evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from . import mvp_pipeline as pipeline

MODULE = 'pictoglyphml.experiments.'


def newest(root, pattern):
    matches = sorted(p for p in Path(root).glob(pattern) if p.is_dir())
    return matches[-1] if matches else None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding='utf-8')
    tmp.replace(path)


class Workflow:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.report = {'status': 'RUNNING', 'training_approved': False, 'stages': {}}
        self.save()

    def save(self):
        json_write(self.output / 'workflow.json', self.report)

    def record(self, stage, status, **details):
        self.report['stages'][stage] = {'status': status, **details}
        self.save()
        print(f'{stage}: {status}', flush=True)

    def command(self, stage, module, *args):
        log = self.output / f'{stage}.log'
        self.record(stage, 'RUNNING', log=str(log))
        argv = [sys.executable, '-B', '-u', '-m', MODULE + module, *map(str, args)]
        env = os.environ.copy()
        env.setdefault('OMP_NUM_THREADS', '4')
        env.setdefault('OPENBLAS_NUM_THREADS', '4')
        env.setdefault('MKL_NUM_THREADS', '4')
        try:
            with log.open('x', encoding='utf-8') as f, subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', env=env) as child:
                try:
                    for line in child.stdout:
                        f.write(line)
                        f.flush()
                        print(line, end='', flush=True)
                except KeyboardInterrupt:
                    child.terminate()
                    child.wait()
                    raise
                rc = child.wait()
        except KeyboardInterrupt:
            self.record(stage, 'INTERRUPTED', log=str(log))
            raise
        self.record(stage, 'COMPLETE' if rc == 0 else 'FAILED', exit_code=rc, log=str(log))
        return rc == 0


def wait_audit(path, wait, timeout, poll=15):
    if path is None:
        return None
    deadline = time.monotonic() + timeout
    while True:
        summary = path / 'summary.json'
        if summary.is_file() and (path / 'issues.json').is_file():
            result = pipeline.read(summary)
            if result.get('status') != 'LIBRARY_COVERAGE_AUDIT' or not (path / 'inventory.csv').is_file() or not (path / 'issues.json').is_file():
                raise ValueError(f'Incomplete or invalid audit: {path}')
            return result
        if not wait or time.monotonic() >= deadline:
            return None
        print(f'Waiting for existing audit: {path.name}', flush=True)
        time.sleep(min(poll, max(0, deadline-time.monotonic())))


def source_runs(exp):
    return [p for p in sorted(exp.iterdir()) if p.is_dir() and p.name.startswith(('multiscript-embeddings-v2-', 'multiscript-archives-v2-', 'multiscript-archives-v3-ethiopic-', 'multiscript-egyptian-reference-v1-')) and all((p / name).is_file() for name in ('summary.json', 'observations.jsonl', 'embeddings.npz'))]


def preserve_pilot(pack, prepared):
    pilot = pack / 'reviews-devanagari-pilot.json'
    if not pilot.is_file():
        return prepared
    data = pipeline.read(prepared)
    reference = pipeline.read(pilot)
    if reference['manifestSha256'] != data['manifestSha256']:
        raise ValueError('Pilot review manifest mismatch')
    old = {item['recordId']: item for item in reference['reviews']}
    for item in data['reviews']:
        previous = old.get(item['recordId'])
        if previous and all(item.get(k) == previous.get(k) for k in ('decision', 'geometry', 'reviewer', 'evidence')) and not item.get('scriptKey'):
            item['scriptKey'] = previous.get('scriptKey', '')
    output = prepared.with_name('reviews-approved-compatible.json')
    pipeline.write(output, data)
    return output


def run(args, work):
    exp, root, pack = args.experiments.resolve(strict=True), args.root.resolve(strict=True), args.pack.resolve(strict=True)
    manifest, reviews = pack / 'manifest.json', pack / 'reviews.json'
    frozen = work.output / 'reviews-input.json'
    shutil.copyfile(reviews, frozen)
    pipeline.joined(manifest, frozen)
    registry = args.registry
    if registry is None:
        registry = next((p for p in (pack / 'licence-registry-approved.json', pack / 'licence-registry.json') if p.is_file()), None)
    if registry is None:
        registry = work.output / 'licence-registry.json'
        if not work.command('registry', 'mvp_pipeline', 'registry', '--manifest', manifest, '--reviews', frozen, '--output', registry):
            return
    else:
        registry = Path(registry).resolve(strict=True)
        dest = work.output / 'licence-registry-input.json'
        shutil.copyfile(registry, dest)
        registry = dest
        work.record('registry', 'REUSED', path=str(registry))
    if pipeline.read(registry)['manifestSha256'] != digest(manifest):
        raise ValueError('Registry belongs to a different review queue')
    if not work.command('metadata', 'mvp_pipeline', 'metadata', '--manifest', manifest, '--reviews', frozen, '--output', work.output / 'metadata'):
        return
    for i, collection in enumerate(args.approve_known):
        approved = work.output / f'licence-registry-approved-{i+1}.json'
        if not work.command(f'approve-{i+1}', 'mvp_pipeline', 'approve-known', '--registry', registry, '--root', root, '--collection', collection, '--reviewer', args.reviewer, '--output', approved):
            return
        registry = approved
    work.record('effective-registry', 'READY', path=str(registry), approved_sources=sum(e['decision']=='APPROVED_LOCAL' for e in pipeline.read(registry)['entries']))
    prepared = work.output / 'reviews-approved.json'
    if not work.command('prepare-import', 'mvp_pipeline', 'prepare-import', '--pack', pack, '--reviews', frozen, '--registry', registry, '--root', root, '--output', prepared):
        return
    prepared = preserve_pilot(pack, prepared)
    n = len(pipeline.read(prepared)['reviews'])
    if n:
        if not work.command('dry-run-import', 'observation_review_import', 'import', '--pack', pack, '--reviews', prepared, '--root', root):
            return
    else:
        work.record('dry-run-import', 'BLOCKED', reason='No eligible reviewed observations; licence evidence outstanding')
    validation = exp / 'met-screening-validation-20261211-165027'
    loc = exp / 'met-localisation-20261211-165027'
    review_csv = validation / 'screening_review.csv'
    if review_csv.is_file():
        work.command('met-validation', 'met_localisation', 'validate-threshold', '--batch', validation, '--review', review_csv, '--localisation', loc, '--output', work.output / 'met-validation')
    else:
        work.record('met-validation', 'BLOCKED', reason='Independent human review CSV missing; not retuning threshold')
    audit = args.audit.resolve(strict=True) if args.audit else newest(exp, 'library-coverage-*')
    work.record('audit', 'CHECKING_EXISTING', path=str(audit) if audit else None)
    result = wait_audit(audit, args.wait_for_audit, args.audit_timeout)
    if result is not None and Path(result['root']).resolve() != root:
        raise ValueError('Existing audit uses another data root')
    if result is None:
        work.record('audit', 'BLOCKED', reason='Existing audit not complete or missing; no second scan started')
    else:
        work.record('audit', 'COMPLETE', path=str(audit), hashed_subset_coverage=result.get('hashed_subset_coverage'), note='Pre-workflow audit; not refreshed after inference')
    if args.infer:
        if result is None:
            work.record('image-embeddings', 'BLOCKED', reason='Wait for the existing inventory before starting another intensive disk job')
        elif not any(e['decision']=='APPROVED_LOCAL' for e in pipeline.read(registry)['entries']):
            work.record('image-embeddings', 'BLOCKED', reason='No approved source fingerprints')
        else:
            queue = exp / ('eligible-embeddings-workflow-' + digest(registry)[:16])
            exclusions = [exp / 'met-screening-20261210-153315', validation]
            common = ['--root', root, '--experiments', exp, '--cache', exp / 'mmm-siglip2-v1', '--registry', registry, '--output', queue, '--device', args.device, '--limit', args.limit, '--batch-size', args.batch_size]
            for batch in exclusions:
                common.extend(['--exclude-batch', batch])
            for i in range(1, args.max_chunks+1):
                if not work.command(f'embedding-chunk-{i}', 'eligible_embedding_queue', *common):
                    work.record('image-embeddings', 'FAILED', queue=str(queue))
                    break
                summary = pipeline.read(queue / 'summary.json')
                if summary['new_this_invocation'] < args.limit:
                    work.record('image-embeddings', 'APPROVED_QUEUE_EXHAUSTED', queue=str(queue), records=summary['records'], issues=summary['issue_counts'])
                    break
            else:
                work.record('image-embeddings', 'CHECKPOINTED', queue=str(queue), records=summary['records'], reason='Chunk limit reached; rerun same registry and profile to resume')
    else:
        work.record('image-embeddings', 'NOT_REQUESTED')
    if args.import_reviewed:
        if n == 0 or result is None:
            work.record('live-import', 'BLOCKED', reason='No eligible reviewed observations or inventory still pending')
        elif work.report['stages'].get('image-embeddings',{}).get('status') == 'FAILED':
            work.record('live-import', 'BLOCKED', reason='Inference failed; check logs before proceeding')
        else:
            work.command('live-import', 'observation_review_import', 'import', '--pack', pack, '--reviews', prepared, '--root', root, '--execute', '--embed')
    else:
        work.record('live-import', 'NOT_REQUESTED', path=str(prepared))
    if args.compare:
        runs = source_runs(exp)
        snap = work.output / 'observation-snapshot.json'
        if not runs:
            work.record('comparison', 'BLOCKED', reason='Original pinned embedding runs unavailable')
        elif work.command('snapshot', 'mvp_pipeline', 'snapshot', '--output', snap):
            compare_args = ['compare', '--snapshot', snap, '--output', work.output / 'comparison']
            for p in runs:
                compare_args.extend(['--run', p])
            if work.command('comparison', 'mvp_pipeline', *compare_args):
                summary = pipeline.read(work.output / 'comparison' / 'summary.json')
                work.record('comparison', summary['status'], baseline=summary.get('baseline'))
        else:
            work.record('comparison', 'BLOCKED', reason='Live snapshot failed; inspect snapshot log')
    else:
        work.record('comparison', 'NOT_REQUESTED')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('research/datasets'))
    p.add_argument('--experiments', type=Path, default=Path('research/experiments'))
    p.add_argument('--pack', type=Path)
    p.add_argument('--registry', type=Path)
    p.add_argument('--audit', type=Path)
    p.add_argument('--wait-for-audit', action='store_true')
    p.add_argument('--audit-timeout', type=int, default=12*60*60)
    p.add_argument('--approve-known', action='append', default=[])
    p.add_argument('--reviewer', default='')
    p.add_argument('--infer', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-chunks', type=int, default=1)
    p.add_argument('--import-reviewed', action='store_true')
    p.add_argument('--compare', action='store_true')
    a = p.parse_args()
    if not 1 <= a.limit <= 10000 or not 1 <= a.batch_size <= 64 or a.max_chunks < 1 or a.audit_timeout < 0:
        p.error('Invalid inference or wait limits')
    if a.approve_known and not a.reviewer.strip():
        p.error('Explicit operator name required for licence approval')
    if (a.import_reviewed or a.compare) and not os.environ.get('PICTOGLYPH_RESEARCH_IMPORT_TOKEN'):
        token_path = Path.home() / '.config/pictoglyph/research-import-token'
        if token_path.is_file():
            os.environ['PICTOGLYPH_RESEARCH_IMPORT_TOKEN'] = token_path.read_text().strip()
    a.experiments = a.experiments.resolve(strict=True)
    a.pack = a.pack or newest(a.experiments, 'multiscript-review-*')
    if a.pack is None:
        p.error('No prepared review queue found')
    lock = a.experiments / '.mvp-workflow.lock'
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        p.error('Workflow already running or stale workflow lock exists; inspect before removing')
    try:
        os.write(fd, str(os.getpid()).encode())
        name = 'mvp-workflow-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        work = Workflow(a.experiments / name)
        try:
            run(a, work)
            work.report['status'] = 'STAGES_REPORTED_NOT_MVP_CERTIFICATION'
        except KeyboardInterrupt:
            work.report['status'] = 'INTERRUPTED'
            raise
        except Exception as exc:
            work.report['status'] = 'FAILED'
            work.report['error'] = str(exc)
            raise
        finally:
            work.save()
            print(f'Workflow report: {work.output / "workflow.json"}', flush=True)
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)
    if any(s['status']=='FAILED' for s in work.report['stages'].values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
