import argparse
import base64
import csv
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

NAMES = 'ka kha ga gha kna cha chha ja jha yna taamatar thaa daa dhaa adna tabala tha da dha na pa pha ba bha ma yaw ra la waw motosaw petchiryakha patalosaw ha chhya tra gya'.split()
GLYPHS = 'क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह क्ष त्र ज्ञ'.split()
MAPPING = {f'devanagari-uci:character_{i}_{name}': glyph for i, (name, glyph) in enumerate(zip(NAMES, GLYPHS), 1)}
MAPPING.update({f'devanagari-uci:digit_{i}': chr(0x966 + i) for i in range(10)})
EVIDENCE = 'https://ashokpant.github.io/publications/ashok_2015_deep.pdf#page=2'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def codepoints(glyph):
    return ' '.join(f'U+{ord(character):04X}' for character in glyph)


def order(label):
    fields = label.split(':', 1)[1].split('_')
    return fields[0] == 'digit', int(fields[1])


def run(release, output, samples=8):
    release, output = Path(release).resolve(strict=True), Path(output).resolve()
    if output.exists() or output.is_relative_to(release) or not 1 <= samples <= 20:
        raise ValueError('Use a new review directory outside the frozen release and 1–20 samples')
    summary_path, manifest, labels = (release / name for name in ('summary.json', 'candidate-release.csv', 'label-review.csv'))
    report = json.loads(summary_path.read_text(encoding='utf-8'))
    if report['status'] != 'RELEASE_DRAFT_REVIEW_REQUIRED' or report['training_approved'] is not False or digest(manifest) != report['manifest_sha256'] or digest(labels) != report['label_review_sha256']:
        raise ValueError('Draft evidence changed or unexpected approval status')
    with labels.open(encoding='utf-8', newline='') as stream:
        source_labels = list(csv.DictReader(stream))
    if len(source_labels) != len(MAPPING) or {r['source_label'] for r in source_labels} != set(MAPPING):
        raise ValueError('Publisher class list does not match proposed mapping')
    counts = Counter()
    selected = defaultdict(list)
    with manifest.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            label, part = row['label'], row['partition']
            if label not in MAPPING or part not in ('train', 'validation', 'test') or row['training_approved'] != 'false':
                raise ValueError('Unexpected manifest row')
            counts[label, part] += 1
            if part == 'train' and row['source_partition'] == 'train':
                selected[label].append((row['sha256'], row['image_path']))
            elif part == 'train':
                raise ValueError('Test promotion detected')
    if any(counts[r['source_label'], p] != int(r[p]) for r in source_labels for p in ('train', 'validation', 'test')):
        raise ValueError('Class counts changed')
    cards = []
    output_rows = []
    for row in sorted(source_labels, key=lambda r: order(r['source_label'])):
        label = row['source_label']
        glyph = MAPPING[label]
        images = []
        for sha, relative in sorted(selected[label])[:samples]:
            path = (release / relative).resolve(strict=True)
            if not path.is_relative_to(release) or path.suffix != '.png' or digest(path) != sha:
                raise ValueError('Sample image changed or invalid path')
            data = base64.b64encode(path.read_bytes()).decode('ascii')
            images.append(f'<img src="data:image/png;base64,{data}" alt="Training sample" title="{sha}">')
        if not images:
            raise ValueError(f'No training samples for {label}')
        cards.append(f'<section><h2>{html.escape(label)}</h2><p class="glyph">{glyph}</p><p>{codepoints(glyph)}</p><div>{"".join(images)}</div><p>Train {row["train"]} | Validation {row["validation"]} | Test {row["test"]}</p></section>')
        output_rows.append(dict(row, candidate_glyph=glyph, candidate_codepoints=codepoints(glyph), review_status='PENDING', evidence=f'Proposed from source class names and publisher character table: {EVIDENCE}'))
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'label-candidates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    page = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Devanagari candidate identity review</title><style>body{font:16px system-ui,sans-serif;margin:28px;background:#f5f5f2;color:#202524}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}section{background:white;border:1px solid #ccc;padding:16px;border-radius:8px}h2{font-size:14px;overflow-wrap:anywhere}.glyph{font-size:48px;margin:0}img{width:64px;height:64px;image-rendering:pixelated;margin:2px}p{font-size:14px}</style><h1>Devanagari candidate identity review</h1><p>Proposed identities only. Samples from training partition only. No database identity or training approval is established.</p><main>' + ''.join(cards) + '</main></html>'
    (output / 'label-review.html').write_text(page, encoding='utf-8')
    print(f'{len(output_rows)} proposed identities; review remains pending. {output}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--samples', type=int, default=8)
    args = parser.parse_args()
    run(args.release, args.output, args.samples)


if __name__ == '__main__':
    main()
