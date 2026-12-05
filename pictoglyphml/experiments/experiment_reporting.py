from html import escape
from pathlib import Path


COLOURS = {'EASY': '#347a62', 'MODERATE': '#b58b39', 'COMPLEX': '#b65d53'}


def text(value):
    return escape(str(value), quote=True)


def table(headers, rows):
    head = ''.join(f'<th scope="col">{text(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{text(v)}</td>' for v in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def stacked_bars(rows, categories, unit='lines'):
    output = []
    for name, values in rows:
        counts = [values.get(k, 0) for k in categories]
        if any(type(v) is not int or v < 0 for v in counts):
            raise ValueError('Expected non-negative integer counts')
        total = sum(counts)
        label = ', '.join(f'{k}: {v}' for k, v in zip(categories, counts))
        segments = ''.join(f'<span style="width:{100*v/total:.8f}%;background:{COLOURS.get(k, "#77818b")}" title="{text(k)}: {v}"></span>' for k, v in zip(categories, counts) if total and v)
        output.append(f'<div class="bar-row"><strong>{text(name)}</strong><div class="bar" role="img" aria-label="{text(label)}">{segments}</div><small>{text(label)} · {total} {text(unit)}</small></div>')
    legend = ''.join(f'<span><i style="background:{COLOURS.get(k, "#77818b")}"></i>{text(k)}</span>' for k in categories)
    return '<div class="legend">' + legend + '</div>' + ''.join(output)


def paragraph(value):
    return f'<p>{text(value)}</p>'


def section(title, body):
    return f'<section><h2>{text(title)}</h2>{body}</section>'


def document(title, subtitle, sections):
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{text(title)}</title><style>
*{{box-sizing:border-box}}body{{font:16px/1.55 system-ui,sans-serif;color:#24343c;background:#f2f5f5;margin:0}}main{{max-width:1120px;margin:auto;padding:28px 20px 64px}}header{{border-bottom:3px solid #347a62;padding-bottom:14px}}h1{{font-size:clamp(24px,4vw,36px);line-height:1.15;margin:10px 0}}h2{{font-size:21px;margin:0 0 16px}}p{{margin:8px 0}}section{{margin-top:20px;border:1px solid #d9e1e4;border-radius:10px;background:white;padding:20px}}small{{color:#55636c;display:block}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:9px 12px;text-align:left;border-bottom:1px solid #d9e1e4;overflow-wrap:anywhere}}th{{background:#edf2f2}}.bar-row{{margin:16px 0}}.bar{{display:flex;height:22px;background:#edf2f2;border-radius:4px;overflow:hidden;margin:5px 0}}.legend{{display:flex;flex-wrap:wrap;gap:18px;font-size:14px}}.legend i{{display:inline-block;width:12px;height:12px;margin-right:6px;border-radius:2px}}@media print{{body{{background:white}}section{{break-inside:avoid}}.bar span,.legend i{{print-color-adjust:exact}}}}
</style></head><body><main><header><small>PictoGlyph / Research experiments</small><h1>{text(title)}</h1>{paragraph(subtitle)}</header>{''.join(sections)}</main></body></html>'''


def write_report(path: Path, content):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)
