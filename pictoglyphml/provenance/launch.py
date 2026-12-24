"""Run an experiment in its original working directory with a separate evidence directory."""

import argparse
import re
import subprocess
from pathlib import Path

from .capture import EXTERNAL_REPORTS, capture, fingerprint
from .decision import _criteria
from .files import encode, linked, read, sha256, write_bundle
from .historical import _local, _protected


def add_launch(commands):
    parser = commands.add_parser('run', help='Capture a foreground experiment in another checkout')
    parser.add_argument('--capture', type=Path, required=True, help='New private directory for this attempt')
    parser.add_argument('--output', type=Path, required=True, help='Child output directory containing summary.json')
    parser.add_argument('--input', action='append', required=True, metavar='ROLE=FILE', help='Repeat for each dataset or manifest')
    parser.add_argument('--code', type=Path, required=True, help='Runner source file')
    parser.add_argument('--config', type=Path, help='Configuration file to fingerprint')
    parser.add_argument('--criteria', type=Path, help='JSON array of ordered selection criteria')
    parser.add_argument('--seed', type=int, action='append', default=[])
    parser.add_argument('--resume', action='store_true', help='Permit an existing child output. Pass resume flags to the child separately')
    parser.add_argument('argv', nargs=argparse.REMAINDER, help='-- COMMAND [ARG ...]')


def _fingerprint(path):
    return fingerprint(_local(path))


def _inputs(items):
    inputs = {}
    for item in items:
        name, _, filename = item.partition('=')
        if not filename or not re.fullmatch('[a-z][a-z0-9_]{0,47}', name) or name in inputs:
            raise ValueError('Use distinct lowercase input roles as ROLE=FILE')
        inputs[name] = Path(filename)
    return inputs


def _reports(output):
    _local(output)
    reports, hashes = {}, {}
    if (output / 'evaluation_manifest.json').exists():
        raise ValueError('Held-out evaluations are excluded')
    for name in EXTERNAL_REPORTS:
        path = output / (name + '.json')
        if linked(path):
            raise ValueError('Linked reports are excluded')
        if not path.exists():
            continue
        report, hashes[name + '_sha256'] = read(path, 32 << 20)
        if not isinstance(report, dict) or not report or _protected(output, report):
            raise ValueError('Expected a development report')
        reports[name] = report
    return reports, hashes


def _outcome(output, before):
    reports, hashes = _reports(output)
    for name in ('progress', 'status'):
        if name not in reports:
            continue
        status = reports[name].get('status')
        if status in ('PAUSED', 'INTERRUPTED', 'FAILED'):
            if hashes[name + '_sha256'] == before.get(name + '_sha256'):
                raise ValueError('Existing run state was not updated')
            return status, hashes
        if status not in ('COMPLETED', 'COMPLETE', 'EARLY_STOPPED'):
            raise ValueError('Incomplete experiment state')
    if 'summary' not in reports or before.get('summary_sha256') == hashes['summary_sha256']:
        raise ValueError('Expected a new or changed summary.json')
    summary = reports['summary']
    if 'evaluation_count' in summary and 'comparisons' in summary:
        progress = reports.get('progress', {})
        count = summary['evaluation_count']
        if (type(count) is not int or count < 1 or progress.get('status') != 'COMPLETED'
                or progress.get('completed') != count or progress.get('total') != count
                or summary.get('status') != 'COMPLETED_DEVELOPMENT'
                or any(doc.get('reserved_test_evaluated') is not False for doc in (summary, progress))):
            raise ValueError('Missing or inconsistent recognition progress ledger')
    if summary.get('status') not in (None, 'COMPLETE', 'COMPLETED', 'COMPLETED_DEVELOPMENT', 'EARLY_STOPPED',
                                     'DEVELOPMENT_ONLY', 'DEVELOPMENT_VALIDATION_ONLY', 'PROVISIONAL_DEVELOPMENT_ONLY'):
        raise ValueError('Summary does not declare a finished development experiment')
    return 'COMPLETED', hashes


def run_command(args):
    if len(args.argv) < 2 or args.argv[0] != '--':
        raise ValueError('Supply the foreground command after --')
    command = args.argv[1:]
    directory, output = _local(args.capture), _local(args.output)
    if directory.is_relative_to(output) or output.is_relative_to(directory):
        raise ValueError('Keep the capture directory separate from the experiment output')
    if output.exists() != args.resume or (args.resume and not output.is_dir()):
        raise ValueError('Choose a new experiment output or use --resume with an existing directory')
    _, before = _reports(output)
    inputs = _inputs(args.input)
    parameters = {'command_sha256': sha256(encode(command)), 'resume': args.resume}
    parameters.update({'prior_' + k: v for k, v in before.items()})
    selection = {'kind': 'unspecified'}
    if args.criteria:
        criteria, parameters['criteria_sha256'] = read(_local(args.criteria), 1 << 20)
        selection = {'kind': 'declared', 'criteria': _criteria(criteria)}
    if args.config:
        if 'configuration' in inputs:
            raise ValueError('Declare a configuration file only once')
        inputs['configuration'] = args.config
    fingerprints = {k: _fingerprint(v) for k, v in inputs.items()}
    implementation = {'runner': _fingerprint(args.code)}
    write_bundle(directory, {})
    with capture(directory, experiment='external', seeds=args.seed, inputs=fingerprints, parameters=parameters,
                 selection=selection, implementation=implementation) as record:
        code = subprocess.run(command, shell=False, check=False).returncode
        results = {'exit_code': code}
        if code:
            status = 'INTERRUPTED' if code < 0 or code in (130, 143) else 'FAILED'
        else:
            if any(_fingerprint(v) != fingerprints[k] for k, v in inputs.items()) or _fingerprint(args.code) != implementation['runner']:
                raise ValueError('Input or implementation changed during the experiment')
            status, hashes = _outcome(output, before)
            results.update(hashes)
        record.complete(results=results, files=[], status=status)
    if code < 0:
        return 128 - code
    return code or int(status in ('FAILED', 'INTERRUPTED'))
