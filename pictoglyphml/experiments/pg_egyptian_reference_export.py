"""Export a bounded, reference-only Egyptian sample using the current raw encoder."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from . import pg_multiscript_explorer as ex


def reference_rows(cache, limit, seed):
    import csv
    cache = Path(cache)
    profile = json.loads((cache / 'embedding_profile.json').read_text())
    key = profile.pop('profile_sha256')
    if key != hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest() or profile['split_sha256'] != ex.digest(cache / 'split.csv'):
        raise ValueError('Cache fingerprint mismatch')
    if profile['model'] != ex.MODEL or profile['revision'] != ex.REVISION or 'RGB' not in profile['variants']:
        raise ValueError('Incompatible Egyptian cache')
    with (cache / 'split.csv').open(newline='', encoding='utf-8-sig') as f:
        eligible = [r for r in csv.DictReader(f) if r['benchmark_status'] == 'ELIGIBLE']
    from .pg_research_common import audit_rows
    audit_rows(eligible)
    rows = sorted((r for r in eligible if r['partition'] == 'reference'), key=lambda r: r['sha256'])
    random.Random(seed).shuffle(rows)
    rows = rows[:limit]
    if not rows:
        raise ValueError('No eligible reference images')
    with closing(sqlite3.connect((cache / 'embeddings.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)) as db:
        vectors = []
        for row in rows:
            found = db.execute('SELECT dimension, vector FROM vectors WHERE profile=? AND checksum=? AND variant=?', (key, row['sha256'], 'rgb')).fetchall()
            if len(found) != 1 or found[0][0] != 768 or len(found[0][1]) != 3072:
                raise ValueError('Missing or invalid reference vector')
            v = np.frombuffer(found[0][1], dtype='<f4').copy()
            if not np.isfinite(v).all() or abs(np.linalg.norm(v)-1) > 1e-4:
                raise ValueError('Non-unit reference vector')
            vectors.append(v)
    return rows, np.stack(vectors), key, profile


def export(cache, root, output, encoder, profile, limit=200, batch_size=8, seed=2026):
    from .pg_image_augmentation import SourceLocator
    cache, root, output = map(lambda p: Path(p).resolve(), (cache, root, output))
    if output.exists() or output.is_relative_to(cache) or output.is_relative_to(root) or not 1 <= limit <= 2000 or not 1 <= batch_size <= 64:
        raise ValueError('Fresh output outside cache/source and bounded limit required')
    rows, cached, key, cache_profile = reference_rows(cache, limit, seed)
    locator = SourceLocator(root)
    records, vectors, similarities = [], [], []
    for start in range(0, len(rows), batch_size):
        images = []
        for row in rows[start:start+batch_size]:
            path = locator.locate(row)
            if ex.digest(path) != row['sha256']:
                raise ValueError('Changed source')
            with Image.open(path) as im:
                if im.width*im.height > 25_000_000:
                    raise ValueError('Image pixel limit')
                images.append(im.convert('RGB'))
            records.append({'record_id':'mmm-reference:'+row['sha256'], 'collection':'mmm-egyptian-reference', 'path':path.relative_to(root).as_posix(), 'kind':'image', 'image_sha256':row['sha256'], 'source_partition':'reference', 'partition':'unassigned', 'training_approved':False, 'canonical_observation':False, 'source_script_hint':'Egyptian Hieroglyphic', 'source_language_code':'', 'content_granularity':'SOURCE_SIGN_UNVERIFIED', 'width':images[-1].width, 'height':images[-1].height, 'source_row_metadata':{k:row.get(k,'') for k in ('gardiner_label','style','source_document','document_component','material','period','region')}})
        encoded = np.asarray(encoder(images), dtype=np.float32)
        expected = cached[start:start+len(images)]
        if encoded.shape != expected.shape or not np.isfinite(encoded).all() or not np.allclose(np.linalg.norm(encoded,axis=1),1,atol=1e-4):
            raise ValueError('Invalid replay vector')
        agreement = np.sum(encoded*expected, axis=1)
        if np.min(agreement) < .99:
            raise ValueError(f'Cache replay disagreement: {float(np.min(agreement)):.6f}; do not combine')
        similarities.extend(agreement.tolist()); vectors.extend(encoded)
        print(f'Egyptian reference replay: {len(records)}/{len(rows)}', flush=True)
    output.mkdir(parents=True)
    with (output/'observations.jsonl').open('x',encoding='utf-8') as f:
        for row in records: f.write(json.dumps(row,ensure_ascii=True)+'\n')
    np.savez_compressed(output/'embeddings.npz',record_ids=np.asarray([r['record_id'] for r in records]),vectors=np.stack(vectors))
    result={'status':'EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS','training_approved':False,'records':len(records),'protocol':{'root':str(root),'profile':profile,'seed':seed,'reference_cache_profile':key,'split_sha256':cache_profile['split_sha256'],'implementation_sha256':ex.digest(__file__)},'minimum_cache_replay_cosine':min(similarities),'mean_cache_replay_cosine':float(np.mean(similarities)),'notes':['Reference only; validation/test image bytes and vectors not loaded. New RGB vectors replayed against cached RGB, never shape or learned vectors. Source labels unverified.']}
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2)); return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','root','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--limit',type=int,default=200); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--seed',type=int,default=2026); p.add_argument('--device',default='cuda')
    a=p.parse_args()
    import torch, transformers
    from . import pg_image_augmentation as aug
    encoder=aug.FrozenImageEncoder({'model':ex.MODEL,'revision':ex.REVISION},a.device)
    profile={'model':ex.MODEL,'revision':ex.REVISION,'device':str(encoder.device),'hardware':torch.cuda.get_device_name(encoder.device) if encoder.device.type=='cuda' else 'cpu','dtype':str(next(encoder.model.parameters()).dtype),'torch':str(torch.__version__),'transformers':transformers.__version__,'numpy':np.__version__,'pillow':Image.__version__,'encoder_sha256':ex.digest(aug.__file__)}
    export(a.cache,a.root,a.output,encoder,profile,a.limit,a.batch_size,a.seed)

if __name__=='__main__': main()
