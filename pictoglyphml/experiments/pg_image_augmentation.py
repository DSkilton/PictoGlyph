"""Reference-only glyph augmentation and occurrence-level pooling pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw
from torch.nn import functional as F

from . import pg_research_common as c
from . import pg_symbol_sets as h
from .pg_observation_learning import ModalityFusionEncoder


def pixel_hash(image):
    return hashlib.sha256(f'{image.mode}:{image.width}:{image.height}:'.encode() + image.tobytes()).hexdigest()


def augmentation_views(image):
    image = image.convert('RGB')
    w, hgt = image.size
    if min(w, hgt) < 8:
        return []
    a = np.asarray(image, dtype=np.int16)
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    background = np.median(border, axis=0)
    colour = tuple(int(v) for v in background)
    dx, dy = max(1, round(w * .04)), max(1, round(hgt * .04))
    candidates = []
    for name, padding in [('shift_left_up', (0, 0, 2 * dx, 2 * dy)), ('shift_right_down', (2 * dx, 2 * dy, 0, 0))]:
        candidates.append((name, ImageOps.expand(image, border=padding, fill=colour), {'padding_ltrb': list(padding), 'fill_rgb': list(colour)}))
    tx, ty = int(w * .03), int(hgt * .03)
    for name, margins in [('trim', (tx, ty, tx, ty)), ('crop_asymmetric', (int(w * .05), 0, 0, int(hgt * .05)))]:
        l, t, r, b = margins
        if not any(margins) or w-l-r < 8 or hgt-t-b < 8:
            continue
        strips = [s for s in (a[:, :l], a[:t], a[:, w-r:] if r else a[:, :0], a[hgt-b:] if b else a[:0]) if s.size]
        if any(np.max(np.abs(s - background)) > 18 for s in strips):
            continue
        box = (l, t, w-r, hgt-b)
        candidates.append((name, image.crop(box), {'crop_xyxy': list(box), 'removed_border_max_channel_difference': 18}))
    seen = {pixel_hash(image)}
    result = []
    for name, view, params in candidates:
        digest = pixel_hash(view)
        if digest not in seen:
            result.append((name, view, params, digest)); seen.add(digest)
    return result


class SourceLocator:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.roots = [self.root] + [self.root / 'scripts' / name / 'extracted' for name in ('egyptian-mmm', 'mmm-hieroglyphs')]
        self.roots = [p.resolve() for p in self.roots if p.is_dir()]
        self.index = None
        self.hashes = {}

    def verified(self, paths, checksum):
        for path in sorted(set(paths)):
            path = path.resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                continue
            if path not in self.hashes:
                self.hashes[path] = c.sha(path)
            if self.hashes[path] == checksum:
                return path
        return None

    def locate(self, row):
        if row['partition'] != 'reference':
            raise ValueError('Only reference images may be loaded for augmentation')
        value = row.get('relative_path') or row.get('image_path') or row.get('path')
        if not value:
            raise ValueError('No image path in source manifest')
        rel = Path(value.replace('\\', '/'))
        if '..' in rel.parts:
            raise ValueError('Unsafe source path')
        direct = [rel] if rel.is_absolute() else [r / rel for r in self.roots]
        found = self.verified(direct, row['sha256'])
        if found is not None:
            return found
        if self.index is None:
            self.index = defaultdict(list)
            search = self.roots[1:] or self.roots
            for root in search:
                for path in root.rglob('*'):
                    if path.is_file(): self.index[path.name].append(path)
        found = self.verified(self.index.get(rel.name, []), row['sha256'])
        if found is None:
            raise ValueError(f'Cannot locate checksum-matched reference image: {value}; check --image-root')
        return found


def normalise(matrix):
    a = np.asarray(matrix, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all() or np.any(np.linalg.norm(a, axis=1) <= 1e-8):
        raise ValueError('Invalid image vectors')
    return a / np.linalg.norm(a, axis=1, keepdims=True)


class FrozenImageEncoder:
    def __init__(self, info, device):
        from transformers import AutoProcessor, Siglip2Model
        model, revision = info['model'], info['revision']
        if model != 'google/siglip2-base-patch16-naflex' or not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError(f'Expected pinned SigLIP2 MMM model, got {model}, {revision}; do not mix embedding spaces')
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.model = Siglip2Model.from_pretrained(model, revision=revision, torch_dtype=torch.float16 if self.device.type == 'cuda' else torch.float32).to(self.device).eval()

    def __call__(self, images):
        pixels = [torch.from_numpy(np.array(image.convert('RGB'), dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous() for image in images]
        inputs = {k: v.to(self.device) for k, v in self.processor(images=pixels, return_tensors='pt', input_data_format='channels_first').items()}
        with torch.inference_mode():
            out = self.model.get_image_features(**inputs)
            out = out if torch.is_tensor(out) else out.pooler_output
        return normalise(out.float().cpu().numpy())


def preview(path, original, variants):
    tile = 144
    views = [('original', original)] + [(v[0], v[1]) for v in variants]
    canvas = Image.new('RGB', (tile * len(views), 170), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (name, image) in enumerate(views):
        im = image.copy(); im.thumbnail((tile - 8, 134))
        canvas.paste(im, (i * tile + (tile - im.width)//2, (140-im.height)//2))
        draw.text((i * tile + 4, 148), name, fill='black')
    canvas.save(path)


def build_views(data, locator, encoder, output, batch_size=32, min_cosine=.99, save_images=False, previews=12):
    if any(r['partition'] != ('reference' if i < data.n else 'validation') for i,r in enumerate(data.rows)):
        raise ValueError('Unexpected partition or test record')
    if batch_size < 1 or not 0 < min_cosine <= 1:
        raise ValueError('Invalid encoding settings')
    x = data.x.detach().cpu().numpy().copy()
    sums = x.copy(); pooled = x.copy()
    view_rows, view_ids, vectors, counts, agreements = [], [], [], [], []
    operations = Counter(); pending = []
    with (output / 'occurrence_index.jsonl').open('x', encoding='utf-8') as f:
        for i, row in enumerate(data.rows):
            f.write(json.dumps({'row': i, 'source_record': row}, ensure_ascii=False) + '\n')
    (output / 'previews').mkdir()
    if save_images: (output / 'views').mkdir()
    with (output / 'augmentation_manifest.jsonl').open('x', encoding='utf-8') as manifest:
        for i in range(data.n):
            row = data.rows[i]; path = locator.locate(row)
            with Image.open(path) as im:
                if im.getexif().get(274, 1) != 1 or im.width * im.height > 100_000_000:
                    raise ValueError(f'Unsupported orientation or image size: {path}')
                original = im.convert('RGB')
            variants = augmentation_views(original)
            images = [original] + [v[1] for v in variants]
            pending.append((i, row, path, original, variants, images))
            if sum(len(p[-1]) for p in pending) < batch_size and i+1 < data.n:
                continue
            flattened = [im for p in pending for im in p[-1]]
            encoded = np.concatenate([normalise(encoder(flattened[j:j+batch_size])) for j in range(0,len(flattened),batch_size)])
            if encoded.shape != (len(flattened), x.shape[1]):
                raise ValueError('Embedding dimension or batch size differs from cache')
            offset = 0
            for idx, source, path, original, variants, images in pending:
                z = encoded[offset:offset+len(images)]; offset += len(images)
                agreement = float(z[0] @ x[idx]); agreements.append(agreement)
                if agreement < min_cosine:
                    raise ValueError(f'Original encoding disagrees with frozen cache ({agreement:.5f}) for {path}; inspect preprocessing/model before comparison')
                counts.append(len(variants)); sums[idx] = x[idx] + z[1:].sum(0)
                pooled[idx] = normalise(sums[idx:idx+1])[0]
                if idx < previews: preview(output / 'previews' / f'{idx:06d}.png', original, variants)
                for j, (name, im, params, digest) in enumerate(variants):
                    view_id = f'{source["sha256"]}:{name}:{digest}'
                    record = {'view_id': view_id, 'parent_row': idx, 'parent_sha256': source['sha256'], 'parent_occurrence_id': source['sha256'], 'source_document': source['source_document'], 'document_component': source['document_component'], 'partition': 'reference', 'synthetic': True, 'augmentation_type': name, 'parameters': params, 'pixel_sha256': digest, 'original_size': list(original.size), 'size': list(im.size), 'metadata': {k: source.get(k) for k in c.METADATA_FIELDS}, 'source_relative_path': str(path.relative_to(locator.root))}
                    if save_images:
                        rel = f'views/{idx:06d}-{name}.png'; im.save(output / rel); record['saved_image'] = rel; record['png_sha256'] = c.sha(output / rel)
                    manifest.write(json.dumps(record, ensure_ascii=False) + '\n')
                    operations[name] += 1; view_rows.append(idx); view_ids.append(view_id); vectors.append(z[j+1])
            pending = []
            if (i+1) % 256 < batch_size or i+1 == data.n:
                print(f'Encoded {i+1}/{data.n} reference parents, {len(vectors)} synthetic views', flush=True)
    if not vectors:
        raise ValueError('No distinct augmented views generated')
    np.savez_compressed(output / 'view_vectors.npz', parent_row=np.asarray(view_rows), view_id=np.asarray(view_ids), vectors=np.stack(vectors))
    np.savez_compressed(output / 'occurrence_vectors.npz', sha256=np.asarray([r['sha256'] for r in data.rows]), partition=np.asarray([r['partition'] for r in data.rows]), original=x, pooled=pooled, view_sum=sums, metadata=data.m.cpu().numpy(), synthetic_counts=np.asarray(counts + [0]*(len(x)-data.n)))
    audit = {'reference_parents': data.n, 'validation_originals': len(x)-data.n, 'synthetic_views': len(vectors), 'total_reference_views_including_original': data.n+len(vectors), 'parents_without_synthetic_views': counts.count(0), 'views_per_parent': dict(Counter(str(v) for v in counts)), 'operations': dict(operations), 'original_cache_cosine_min': min(agreements), 'original_cache_cosine_mean': float(np.mean(agreements)), 'mean_original_to_pooled_cosine': float(np.mean(np.sum(x[:data.n]*pooled[:data.n], axis=1))), 'validation_augmented': 0, 'test_augmented': 0}
    c.write_json(output / 'augmentation_audit.json', audit)
    np.savez_compressed(output / 'reference_diagnostics.npz', parent_row=np.arange(data.n), original_cache_cosine=np.asarray(agreements), original_to_pooled_cosine=np.sum(x[:data.n]*pooled[:data.n], axis=1), synthetic_counts=np.asarray(counts))
    return torch.from_numpy(pooled).to(data.device), torch.from_numpy(sums).to(data.device), audit


def matrix_hash(tensor):
    return hashlib.sha256(tensor.cpu().numpy().astype('<f4', copy=False).tobytes()).hexdigest()


def verify_hierarchy(data, directory):
    config = json.loads((directory / 'hierarchy_configuration.json').read_text())
    expected = {'visual_float32': matrix_hash(data.x), 'metadata_float32': matrix_hash(data.m)}
    if config['input_matrix_sha256'] != expected:
        raise ValueError('Hierarchy input matrices differ from current cache')
    rows = [json.loads(line) for line in (directory / 'occurrence_index.jsonl').read_text().splitlines()]
    if len(rows) != len(data.rows) or any((a['row'], a['sha256'], a['partition'], a['document_component'], a['symbol']) != (i, b['sha256'], b['partition'], b['document_component'], data.labels[i]) for i, (a,b) in enumerate(zip(rows,data.rows))):
        raise ValueError('Hierarchy occurrence index mismatch')


@torch.no_grad()
def project(data, x, checkpoint, batch_size):
    state = torch.load(checkpoint, map_location=data.device, weights_only=True)
    if state['classes'] != data.classes or state['image_dim'] != x.shape[1] or state['metadata_dim'] != data.m.shape[1] or state['neighbour_dim'] != 0 or state['mode'] not in ('visual','gated'):
        raise ValueError('Incompatible frozen occurrence checkpoint')
    model = ModalityFusionEncoder(state['image_dim'], state['metadata_dim'], 0, len(data.classes), state['mode'], state['dimension']).to(data.device).eval()
    model.load_state_dict(state['model'])
    parts = []
    for ids in torch.arange(len(x), device=data.device).split(batch_size):
        m = data.m[ids]; present = m.ne(0).any(1)
        parts.append(model(x[ids], m, x.new_zeros((len(ids),0)), present, torch.zeros_like(present))['combined'])
    return torch.cat(parts)


def evaluate(data, pooled, sums, args):
    groups = h.all_reference_groups(data)
    counts = sorted(set(args.support_counts)); common = [k for k,v in groups.items() if len(v) >= max(counts)]
    runs = []; checkpoints = {}
    for seed in args.seeds:
        support = h.nested_supports(groups, seed)
        folder = args.output / f'seed-{seed}'; folder.mkdir()
        c.write_json(folder / 'support_membership.json', {data.classes[k]: [{'row': i, 'sha256': data.rows[i]['sha256'], 'document_component': data.rows[i]['document_component']} for i in ids] for k,ids in support.items()})
        arms = {'raw_original': data.x, 'raw_pooled': pooled, 'raw_flat_views': sums}
        if args.hierarchy:
            for arm in ('visual','fused'):
                path = args.hierarchy / f'seed-{seed}' / f'occurrence_{arm}' / 'model.pt'
                if not path.is_file():
                    if arm == 'fused' and not json.loads((args.hierarchy/'hierarchy_configuration.json').read_text())['metadata_arms_enabled']: continue
                    raise FileNotFoundError(path)
                checkpoints[str(path)] = c.sha(path)
                original = project(data, data.x, path, args.batch_size)
                with np.load(path.parent / 'embeddings.npz', allow_pickle=False) as saved:
                    previous = torch.from_numpy(saved['combined']).to(data.device)
                if original.shape != previous.shape or not torch.allclose(original, previous, atol=1e-4, rtol=1e-4):
                    raise ValueError(f'Frozen checkpoint does not reproduce saved occurrence vectors: {path}')
                arms[f'learned_{arm}_original'] = original
                combined = project(data, pooled, path, args.batch_size)
                combined[data.n:] = original[data.n:]
                arms[f'learned_{arm}_pooled'] = combined
        run = {}
        for arm, z in arms.items():
            dest = folder / arm; dest.mkdir()
            if arm.startswith('learned_'):
                np.savez_compressed(dest / 'occurrence_embeddings.npz', vectors=z.cpu().numpy(), rows=np.arange(len(data.rows)))
            run[arm] = h.evaluate_sets(data, z, None, support, counts, common, dest)
            print(f'{seed} {arm}: ' + ', '.join(f'{k} MRR={v["all_classes"]["mrr"]:.4f}' for k,v in run[arm].items()), flush=True)
        runs.append(run)
    aggregate = h.hierarchy_aggregate(runs)
    summary = {'status':'DEVELOPMENT_VALIDATION_ONLY', 'seeds':args.seeds, 'per_seed':runs, 'aggregate':aggregate, 'checkpoint_sha256':checkpoints, 'common_cohort_classes':[data.classes[k] for k in common], 'note':'Reference-only visual views. Flat views uses an unnormalised sum per parent, weighting parents by view count and within-parent agreement. No new historical occurrences. Frozen learned checkpoints are not retrained. No reserved test data.'}
    c.write_json(args.output / 'summary.json', summary)
    with (args.output / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['method','support','cohort','queries','classes_with_requested_support','top_1','top_5','top_10','mrr','macro_top_1'])
        for arm, budgets in aggregate.items():
            for k, cohorts in budgets.items():
                for cohort, result in cohorts.items():
                    if result is not None:
                        first = runs[0][arm][k]
                        writer.writerow([arm,k,cohort,first[cohort]['queries'],first['classes_with_requested_support'],*[result[m]['mean'] for m in ('top_1','top_5','top_10','mrr','macro_top_1')]])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True); p.add_argument('--image-root', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hierarchy', type=Path); p.add_argument('--device', default='auto'); p.add_argument('--batch-size', type=int, default=32); p.add_argument('--min-cache-cosine', type=float, default=.99)
    p.add_argument('--support-counts', nargs='+', type=int, default=[1,3,5,10]); p.add_argument('--seeds', nargs='+', type=int, default=[17,42,73]); p.add_argument('--save-images', action='store_true'); p.add_argument('--previews', type=int, default=12)
    args = p.parse_args(); args.dataset = None
    if min(args.support_counts) < 1 or len(set(args.seeds)) != len(args.seeds) or args.batch_size < 1 or args.previews < 0: p.error('Invalid settings')
    data = c.load(args)
    if args.hierarchy: verify_hierarchy(data, args.hierarchy)
    locator = SourceLocator(args.image_root)
    args.output.mkdir(parents=True, exist_ok=False)
    c.write_json(args.output / 'configuration.json', {'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, 'cache':data.info, 'original_matrix_sha256':matrix_hash(data.x), 'metadata_matrix_sha256':matrix_hash(data.m), 'implementation_sha256':c.sha(__file__), 'torch':str(torch.__version__), 'pillow':Image.__version__, 'scope':'reference-only augmentation; trim/crop heuristic is not expert validation'})
    encoder = FrozenImageEncoder(data.info, data.device)
    pooled, sums, audit = build_views(data, locator, encoder, args.output, args.batch_size, args.min_cache_cosine, args.save_images, args.previews)
    print(json.dumps(audit, indent=2), flush=True)
    evaluate(data, pooled, sums, args)
    print('Augmentation summary:', args.output / 'summary.csv', flush=True)


if __name__ == '__main__': main()
