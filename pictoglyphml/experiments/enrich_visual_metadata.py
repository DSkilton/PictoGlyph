from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

MATERIAL_PROMPTS = {
    'stone': ['A photograph of writing carved into a stone surface.', 'A photograph of an inscribed stone artefact.'],
    'clay': ['A photograph of writing impressed into a clay tablet.', 'A photograph of a baked or unbaked clay tablet with writing.'],
    'ceramic': ['A photograph of writing on a pottery vessel.', 'A photograph of an inscription on a ceramic sherd.'],
    'metal': ['A photograph of lettering engraved on metal.', 'A photograph of an inscribed metal object.'],
    'wood': ['A photograph of writing on wood.', 'A photograph of an inscribed wooden object.'],
    'paper': ['A photograph of handwriting or printing on paper.', 'A photograph of writing on a paper document.'],
    'papyrus': ['A photograph of writing on ancient papyrus.', 'A photograph of a papyrus fragment with visible fibres and writing.'],
    'parchment': ['A photograph of writing on parchment or vellum.', 'A photograph of an old animal skin manuscript.'],
    'textile': ['A photograph of writing on woven textile.', 'A photograph of an inscribed fabric surface.'],
    'glass': ['A photograph of writing on glass.', 'A photograph of an inscribed glass object.'],
    'other_or_unclear': ['A drawing or reproduction rather than a photograph of the original writing surface.', 'A photograph where the writing surface is unclear or multiple materials are visible.'],
}
MAX_BYTES = 128 * 1024 * 1024
PROFILE = 'VISUAL_METADATA_V1'
FIELDS = ['visual_status', 'visual_error', 'visual_sha256', 'visual_width', 'visual_height', 'visual_cache_hit', 'visual_profile', 'visual_model_revision', 'visual_config_sha256', 'visual_writing_decision', 'visual_writing_margin', 'visual_writing_scores', 'visual_material_candidate', 'visual_material_margin', 'visual_material_scores', 'visual_material_reason', 'visual_review_required']


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def group_scores(groups, values):
    if len(groups) != len(values) or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError('Invalid model scores')
    result = {}
    for (task, group, _), value in zip(groups, values):
        result.setdefault(task, {})[group] = max(result.get(task, {}).get(group, 0), value)
    return result


def interpret(scores, width, height, margin, material_margin, positive_groups):
    writing = scores['writing']
    material = scores['material']
    positive = max(sorted(positive_groups), key=writing.__getitem__)
    negative = max(writing[k] for k in writing if k not in positive_groups)
    gap = writing[positive] - negative
    decision = 'REVIEW' if min(width, height) < 64 or abs(gap) < margin else ('CANDIDATE' if gap > 0 else 'LOW_PRIORITY')
    ranked = sorted(material, key=lambda k: (-material[k], k))
    material_gap = material[ranked[0]] - material[ranked[1]]
    candidate = ranked[0] if decision == 'CANDIDATE' and positive == 'inscription' and ranked[0] != 'other_or_unclear' and material_gap >= material_margin else 'UNKNOWN'
    return {'visual_writing_decision': decision, 'visual_writing_margin': gap, 'visual_writing_scores': canonical(writing), 'visual_material_candidate': candidate, 'visual_material_margin': material_gap, 'visual_material_scores': canonical(material), 'visual_review_required': 'true'}


def open_image(data, max_pixels):
    with Image.open(io.BytesIO(data)) as raw:
        if raw.width * raw.height > max_pixels:
            raise ValueError('Image exceeds pixel safety limit')
        return ImageOps.exif_transpose(raw).convert('RGB')


def read_image(path):
    with path.open('rb') as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('Image exceeds compressed byte safety limit')
    return data


class ScoreCache:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (config TEXT, sha TEXT, payload TEXT NOT NULL, PRIMARY KEY (config, sha))')

    def get(self, config, sha):
        row = self.db.execute('SELECT payload FROM scores WHERE config=? AND sha=?', (config, sha)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, config, sha, payload):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO scores VALUES (?, ?, ?)', (config, sha, canonical(payload)))

    def close(self):
        self.db.close()


def apply_source_context(result):
    kind = str(result.get('image_kind', '')).casefold()
    if kind in {'facsimile', 'sign_reference'}:
        result.update(visual_material_candidate='UNKNOWN', visual_material_reason='source_kind_not_original_surface')
    else:
        result['visual_material_reason'] = 'prompt_candidate_requires_review' if result.get('visual_material_candidate') not in {'UNKNOWN', '', None} else 'insufficient_visual_evidence'
    return result


def enrich_row(row, root, cache, config_hash, revision, infer, max_pixels):
    result = dict(row)
    result.update(dict.fromkeys(FIELDS, ''))
    result.update(visual_profile=PROFILE, visual_model_revision=revision, visual_config_sha256=config_hash, visual_review_required='true', visual_cache_hit='false')
    try:
        path = Path(row['image_path']).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Source path outside dataset root or not a regular file')
        data = read_image(path)
        sha = digest(data)
        result['visual_sha256'] = sha
        cached = cache.get(config_hash, sha)
        if cached is not None:
            result.update(cached, visual_cache_hit='true', visual_status='SCORED')
            return apply_source_context(result)
        image = open_image(data, max_pixels)
        result.update(visual_width=image.width, visual_height=image.height)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        result.update(visual_status='ERROR', visual_error=f'{type(exc).__name__}: {exc}'[:500])
        return result
    payload = dict(visual_width=image.width, visual_height=image.height, **infer(image))
    cache.put(config_hash, sha, payload)
    result.update(payload, visual_status='SCORED')
    return apply_source_context(result)


def main():
    from .triage_archaeological_images import MODEL_ID, PROMPTS, POSITIVE_GROUPS, MAX_PIXELS

    parser = argparse.ArgumentParser(description='Read-only visual writing/material enrichment for a completed image manifest')
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', default='main')
    parser.add_argument('--writing-margin', type=float, default=0.06)
    parser.add_argument('--material-margin', type=float, default=0.06)
    args = parser.parse_args()
    if not all(0 < v <= 1 for v in (args.writing_margin, args.material_margin)):
        parser.error('Margins must be greater than zero and at most one')
    root = args.root.resolve(strict=True)
    manifest_bytes = args.manifest.read_bytes()
    reader = csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8-sig')))
    if not {'image_path', 'source_id'}.issubset(reader.fieldnames or []) or set(reader.fieldnames or []) & set(FIELDS):
        parser.error('Expected original multiscript images.csv, not an enriched CSV')
    rows = list(reader)
    if not rows or any(None in row or any(v is None for v in row.values()) for row in rows):
        parser.error('Empty or malformed manifest')

    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor, Siglip2Model
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use pictoglyph_ml')
    config = AutoConfig.from_pretrained(MODEL_ID, revision=args.revision)
    revision = getattr(config, '_commit_hash', None) or args.revision
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise RuntimeError('Cannot resolve exact model revision; specify --revision with a full commit SHA')
    groups = [(task, group, prompt) for task, prompts in [('writing', PROMPTS), ('material', MATERIAL_PROMPTS)] for group, descriptions in prompts.items() for prompt in descriptions]
    profile = dict(profile=PROFILE, implementation_sha256=digest(Path(__file__).read_bytes()), manifest_sha256=digest(manifest_bytes), model=MODEL_ID, revision=revision, prompts=groups, positive_groups=sorted(POSITIVE_GROUPS), writing_margin=args.writing_margin, material_margin=args.material_margin, preprocessing='EXIF transpose, RGB, native SigLIP2 processor', max_length=64, model_dtype='float16', max_pixels=MAX_PIXELS, max_bytes=MAX_BYTES, torch=str(torch.__version__), transformers=transformers.__version__, pillow=Image.__version__)
    config_hash = digest(canonical(profile).encode())
    out = args.output.resolve()
    if out == root or root in out.parents:
        parser.error('Write reports outside the read-only dataset root, then copy them back')
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / 'profile.json'
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(canonical(profile)):
        parser.error('Output profile or manifest differs; choose a new output directory')
    config_path.write_text(json.dumps(profile, indent=2) + '\n')
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision)
    model = Siglip2Model.from_pretrained(MODEL_ID, revision=revision, torch_dtype=torch.float16).to('cuda').eval()
    texts = [group[2] for group in groups]

    def infer(image):
        inputs = processor(text=texts, images=image, padding='max_length', truncation=True, max_length=64, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            values = torch.sigmoid(model(**inputs).logits_per_image[0].float()).cpu().tolist()
        return interpret(group_scores(groups, values), image.width, image.height, args.writing_margin, args.material_margin, POSITIVE_GROUPS)

    cache = ScoreCache(out / 'scores.sqlite3')
    counts = Counter()
    materials = Counter()
    cache_hits = 0
    partial = out / 'enriched_images.csv.partial'
    try:
        with partial.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=reader.fieldnames + FIELDS)
            writer.writeheader()
            for i, row in enumerate(rows, 1):
                result = enrich_row(row, root, cache, config_hash, revision, infer, MAX_PIXELS)
                writer.writerow(result)
                counts[result['visual_status']] += 1
                cache_hits += result['visual_cache_hit'] == 'true'
                if result['visual_status'] == 'SCORED':
                    materials[result['visual_material_candidate']] += 1
                if i % 100 == 0 or i == len(rows):
                    stream.flush()
                    print(f'{i}/{len(rows)} {dict(counts)} cache_hits={cache_hits}', flush=True)
        partial.replace(out / 'enriched_images.csv')
        summary = dict(generated_at=datetime.now(timezone.utc).isoformat(), manifest=str(args.manifest), manifest_sha256=digest(manifest_bytes), config_sha256=config_hash, status_counts=dict(counts), cache_hits=cache_hits, material_candidates=dict(materials), note='Prompt scores are uncalibrated; source material and rights unchanged. All proposals require review; no sign or training approval.')
        (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        cache.close()
    return 1 if counts['ERROR'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
