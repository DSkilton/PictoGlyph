import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprints(path):
    with Image.open(path) as source:
        if source.width * source.height > 60_000_000:
            raise ValueError('Image exceeds pixel limit')
        image = ImageOps.exif_transpose(source).convert('RGBA')
        background = Image.new('RGBA', image.size, 'white')
        background.alpha_composite(image)
        rgb = background.convert('RGB')
        exact = hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode() + rgb.tobytes()).hexdigest()
        small = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
        bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
        dhash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        return exact, dhash


def distances(reference, query):
    x = np.bitwise_xor(reference, np.uint64(query))
    if hasattr(np, 'bitwise_count'):
        return np.bitwise_count(x)
    lookup = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    return lookup[x.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def run(manifest, root, expected, output, threshold=4):
    manifest, root, output = (Path(p).resolve() for p in (manifest, root, output))
    if output.exists() or output.is_relative_to(root) or not 0 <= threshold <= 64:
        raise ValueError('Use a new output directory outside the images and threshold 0–64')
    if digest(manifest) != expected:
        raise ValueError('Manifest checksum mismatch')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    ids, hashes, groups = set(), set(), {}
    for row in rows:
        if row['training_approved'].lower() != 'true' or row['partition'] not in {'train', 'validation', 'test'}:
            raise ValueError('Unexpected release row')
        if row['id'] in ids or row['sha256'] in hashes or groups.setdefault(row['group'], row['partition']) != row['partition']:
            raise ValueError('Duplicate ID, file hash or crossed group')
        ids.add(row['id']); hashes.add(row['sha256'])
    development = {p: [r for r in rows if r['partition'] == p] for p in ('train', 'validation')}
    if not all(development.values()):
        raise ValueError('Missing development partition')
    results = {}
    for part, selected in development.items():
        values = []
        for i, row in enumerate(selected, 1):
            path = (root / row['image_path']).resolve()
            if not path.is_relative_to(root) or digest(path) != row['sha256']:
                raise ValueError(f'Image checksum/path mismatch: {row["id"]}')
            values.append(fingerprints(path))
            if i % 10000 == 0:
                print(f'{part}: {i:,}/{len(selected):,}', flush=True)
        results[part] = values
    if digest(manifest) != expected:
        raise ValueError('Manifest changed during audit')
    refs, queries = development['train'], development['validation']
    exact_index = defaultdict(list)
    for i, (exact, _) in enumerate(results['train']):
        exact_index[exact].append(i)
    reference = np.array([h for _, h in results['train']], dtype=np.uint64)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (output / 'nearest-review.csv').open('w', newline='', encoding='utf-8') as stream, (output / 'exact-pixel-overlaps.csv').open('w', newline='', encoding='utf-8') as exact_stream:
        fields = ['validation_id','validation_label','validation_path','train_id','train_label','train_path']
        writer = csv.writer(stream); writer.writerow(fields + ['dhash_distance','nearest_ties','review_candidate'])
        exact_writer = csv.writer(exact_stream); exact_writer.writerow(fields + ['decoded_pixel_sha256'])
        for i, (exact, dhash) in enumerate(results['validation']):
            q = queries[i]
            base = [q['id'], q['label'], q['image_path']]
            matches = exact_index.get(exact, [])
            counts['validation_with_exact_pixel_match'] += bool(matches)
            for j in matches:
                r = refs[j]
                exact_writer.writerow(base + [r['id'], r['label'], r['image_path'], exact])
                counts['exact_pixel_pairs'] += 1
            ds = distances(reference, dhash)
            minimum = int(ds.min()); nearest = np.flatnonzero(ds == minimum)
            j = int(nearest[0]); r = refs[j]
            candidate = minimum <= threshold
            writer.writerow(base + [r['id'], r['label'], r['image_path'], minimum, len(nearest), candidate])
            counts['validation_near_hash_candidates'] += candidate
            if (i + 1) % 1000 == 0:
                print(f'Nearest hash: {i+1:,}/{len(queries):,}', flush=True)
    report = {'status':'DEVELOPMENT_VISUAL_OVERLAP_SCREEN_COMPLETE','manifest_sha256':expected,'train':len(refs),'validation':len(queries),'test_images_read':0,'dhash_threshold':threshold,**{k:int(v) for k,v in counts.items()},'limitations':['Exact decoded RGB pixel matches include differently encoded files.','dHash is a heuristic, not proof of duplication; only one nearest reference per validation image is reported, with tie counts.','No writer-level separation, geometric near-duplicate guarantee or test-set audit. No release changes.']}
    (output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description='Read-only training/validation visual overlap screen')
    for name in ('manifest','image-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--threshold',type=int,default=4)
    args = p.parse_args()
    run(args.manifest,args.image_root,args.sha256,args.output,args.threshold)


if __name__ == '__main__':
    main()
