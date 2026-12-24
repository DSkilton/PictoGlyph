"""Produce a private review from saved outputs. No training, downloads or approvals."""
import argparse
import json
import os
import sqlite3
import sys
from html import escape
from pathlib import Path

from .comparison import comparison
from .library import inspect_library
from .scores import collect


def _table(labels, rows):
    headers = ''.join(f'<th>{label}</th>' for label in labels)
    body = []
    for row in rows:
        cells = ''.join(f'<td>{value:,}</td>' if type(value) is int else f'<td>{escape(str(value))}</td>' for value in row)
        body.append(f'<tr>{cells}</tr>')
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _library_html(result):
    rows = sorted(result['failures_by_collection'].items(), key=lambda item: -sum(item[1].values()))
    keys = sorted(k for k in result['qa'] if k != 'PASS')
    failures = _table(['Collection', 'Total excluded', *keys],
                      [(name, sum(counts.values()), *(counts.get(k, 0) for k in keys)) for name, counts in rows])
    sources = _table(['Source path', 'Candidates', 'QA passes', 'Library training approval', 'Checks still required'],
                     [(r['path'], r['audited_unique_candidates'], r['qa_pass'],
                       {True: 'Yes', False: 'No', None: 'Unknown'}[r['library_training_approved']], r['review_required'] or '—')
                      for r in result['sources']])
    paths = _table(['Bullinger path', 'Selected', 'QA passes', 'In source review'],
                   [(r['path'], r['candidates'], r['qa_pass'], 'Yes' if r['listed_in_source_review'] else 'No')
                    for r in result['bullinger_paths']])
    return f'''<h2>Image quality and source review</h2>
    <p>{result["qa_checked"]:,} of {result["candidates"]:,} checked · {result["qa"]["PASS"]:,} passed · {result["qa_pending"]:,} pending</p>
    <p>{escape(result["note"])}</p>{sources if result["sources"] else "<p>Source review unavailable.</p>"}
    {paths if result["bullinger_paths"] else ""}
    <h3>Exclusions by collection</h3>{failures if rows else "<p>No exclusions recorded.</p>"}'''


def _section(kind, root):
    if kind == 'nca':
        plan, rows = collect(root)
        return dict(cohort_sha256=plan['cohort_sha256'], counts=plan['counts'], scores=rows,
                    reserved_test_evaluated=False), comparison(root, plan, rows)
    if kind == 'library':
        result = inspect_library(root)
        return result, _library_html(result)
    from .catmus import prepare, review_html
    result = prepare(root)
    return result, review_html(root, result)


def _document(sections):
    css = Path(__file__).with_name('style.css').read_text(encoding='utf8')
    names = dict(nca='Restoration', context='CATMuS', library='Library QA')
    links = ' '.join(f'<a href="#{k}">{names[k]}</a>' for k in sections)
    body = ''.join(f'<section id="{k}">{fragment}</section>' for k, fragment in sections.items())
    return f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="referrer" content="no-referrer">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <title>PictoGlyph · Research review</title><style>{css}</style></head>
    <body><header><div><small>PictoGlyph &nbsp; / &nbsp; Post-submission</small><h1>Research review</h1>
    <nav>{links}</nav></div></header><main>{body}
    <footer>Private · Local non-commercial research only · This report grants no training or redistribution permissions.</footer>
    </main></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nca', type=Path, help='Completed restoration queue')
    parser.add_argument('--context', type=Path, help='Context directory containing catmus-staged-v2 and the previous audit')
    parser.add_argument('--library', type=Path, help='Library preparation directory')
    parser.add_argument('--output', type=Path, required=True, help='New private review directory')
    args = parser.parse_args(argv)
    inputs = {k: v.resolve() for k, v in vars(args).items() if k != 'output' and v}
    out = args.output.resolve()
    if not inputs or any(out.is_relative_to(folder) or folder.is_relative_to(out) for folder in inputs.values()):
        parser.error('Supply one or more inputs and a separate new output directory.')
    previous = os.umask(0o077)
    try:
        return _write(inputs, out)
    finally:
        os.umask(previous)


def _write(inputs, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    sections, errors = {}, {}
    for kind, root in inputs.items():
        print(f'Checking {kind} in {root}', flush=True)
        try:
            result, sections[kind] = _section(kind, root)
            result = dict(input=str(root), **result)
            content = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
            (out / f'{kind}.json').write_text(content + '\n', encoding='utf8')
            if kind == 'nca':
                for r in result['scores']:
                    if r['ratio'] == .4 and (r['steps'] == r['train_steps'] or r['steps'] == 16):
                        print(' '.join(f'{k}={round(v,5) if isinstance(v,float) else v}' for k, v in r.items()))
            else:
                print(content)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            errors[kind] = str(exc)
            print(f'{kind} failed: {exc}', file=sys.stderr)
            sections[kind] = f'<h2>{kind} unavailable</h2><p>{escape(str(exc))}</p>'
        tmp = out / 'index.html.tmp'
        tmp.write_text(_document(sections), encoding='utf8')
        tmp.replace(out / 'index.html')
        print(f'Review updated: {out / "index.html"}', flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
