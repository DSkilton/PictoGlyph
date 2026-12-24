"""Compare saved validation outputs without importing training code."""
from base64 import b64encode
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image


def _label(model, steps):
    name = {'cnn': 'CNN', 'grid': 'Grid', 'nca': 'NCA'}[model]
    return name if model == 'cnn' else f'{name} · {steps}'


def _tabs(group, panels, default):
    buttons, styles, bodies = [], [], []
    for value, title, body in panels:
        key = f'{group}-{value}'
        checked = ' checked' if value == default else ''
        buttons.append(f'<input type="radio" name="{group}" id="{key}"{checked}><label for="{key}">{title}</label>')
        styles.append(f'#{key}:checked ~ .{key} {{display:block}}')
        bodies.append(f'<div class="panel {key}">{body}</div>')
    return f'<div class="tabs"><style>{"".join(styles)}</style>{"".join(buttons + bodies)}</div>'


def _number(value):
    return '—' if value is None else f'{value:.4f}'


def _table(rows):
    best = min(r['mae'] for r in rows)
    cells = []
    for r in rows:
        name = _label(r['model'], r['train_steps'])
        metrics = ''.join(f'<td>{_number(r[key])}</td>' for key in ('mae', 'iou', 'precision', 'recall'))
        attr = ' class="best"' if r['mae'] == best else ''
        cells.append(f'<tr{attr}><th scope="row">{name}</th><td>{r["steps"]}</td>{metrics}</tr>')
    return ('<div class="scroll"><table><thead><tr><th>Model · trained steps</th><th>Run steps</th>'
            '<th>MAE ↓</th><th>Ink IoU ↑</th><th>Precision ↑</th><th>Recall ↑</th></tr></thead>'
            f'<tbody>{"".join(cells)}</tbody></table></div>')


def _scores(rows):
    panels = []
    for ratio in (.25, .4, .6):
        group = [r for r in rows if r['ratio'] == ratio]
        native = [r for r in group if r['train_steps'] == r['steps']]
        baseline = group[0]
        body = f'''<p>Blank fill MAE <b>{baseline["blank_mae"]:.4f}</b> &nbsp; · &nbsp; All-ink IoU <b>{baseline["all_ink_iou"]:.4f}</b></p>
        {_table(native)}<details><summary>Compare all saved step counts</summary>
        <p>Read across models at 16 run steps to compare the same number of updates.
        Compare a single trained model at different run steps to see what extra updates do.</p>{_table(group)}</details>'''
        panels.append((round(100 * ratio), f'{ratio:.0%} mask', body))
    return _tabs('ratio', panels, 40)


def _sheets(root, plan):
    size = plan['settings']['size']
    count = min(plan['counts']['validation'], 12)
    sheets = defaultdict(dict)
    reference = None
    for job in plan['jobs']:
        path = root / job['name'] / 'examples.png'
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
            raise ValueError(f'Invalid or missing example sheet in {job["name"]}')
        data = path.read_bytes()
        with Image.open(BytesIO(data), formats=['PNG']) as sheet:
            if sheet.mode != 'L' or sheet.size != (4 * size, count * size) or sheet.is_animated:
                raise ValueError(f'Unexpected example layout in {job["name"]}')
            inputs = sheet.crop((0, 0, 3 * size, count * size)).tobytes()
            if reference is None:
                reference = inputs
            if inputs != reference:
                raise ValueError(f'Targets, damaged inputs or masks differ in {job["name"]}')
        label = _label(job['model'], job['steps'])
        sheets[job['seed']][label] = b64encode(data).decode('ascii')
    return count, sheets


def _gallery(root, plan):
    count, sheets = _sheets(root, plan)
    panels = []
    for seed, models in sorted(sheets.items()):
        sources = ''.join(f'.sheet-{seed}-{i}{{background-image:url(data:image/png;base64,{data})}}'
                          for i, data in enumerate(models.values()))
        columns = [('Original', 0, 0), ('Damaged', 0, 1), ('Mask', 0, 2)]
        columns.extend((name, i, 3) for i, name in enumerate(models))
        headers = ''.join(f'<b>{label}</b>' for label, _, _ in columns)
        tiles = []
        for row in range(count):
            y = 100 * row / max(1, count - 1)
            for label, image, col in columns:
                tiles.append(f'<div role="img" aria-label="Example {row+1}, {label}" class="tile sheet-{seed}-{image}" '
                             f'style="background-position:{col * 100 / 3}% {y}%"></div>')
        body = (f'<style>{sources}</style><div class="scroll"><div class="proof" style="--cols:{len(columns)};--rows:{count}">'
                f'{headers}{"".join(tiles)}</div></div>')
        panels.append((seed, f'Seed {seed}', body))
    return _tabs('seed', panels, min(sheets))


def comparison(root: Path, plan: dict, rows: list[dict]) -> str:
    count = plan['counts']
    return f'''<h2>Restoring missing strokes</h2>
    <p>{count["train"]:,} training glyphs · {count["validation"]:,} validation glyphs · {rows[0]["seeds"]} seeds · Synthetic square masks</p>
    <p>Each score averages seed results measured inside the mask. Lower error is better.
    IoU measures how well the predicted ink overlaps the original. Precision measures how much of the predicted ink belongs there.
    Recall measures how much original ink the model recovered. Ink threshold 0.5. A dash indicates an undefined metric.</p>
    {_scores(rows)}
    <p class="note">The green row has the lowest model MAE in that table. Compare it with leaving the hole blank.
    For IoU, compare against marking every missing pixel as ink. The 40% setting was used to select checkpoints.</p>
    <h3>Same glyph, same gap</h3>
    <p>First {min(12, count["validation"])} validation examples at the 40% setting, using each model’s trained step count.
    Black in the mask marks the hidden square. Look for joined strokes and invented ink.</p>
    {_gallery(root, plan)}'''
