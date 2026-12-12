"""Offline, manually bounded Egyptian sign demonstration using frozen visual retrieval."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image

from . import pg_image_augmentation as augmentation
from . import pg_met_localisation as localisation
from . import pg_met_screening as screening
from . import pg_research_common as common
from . import pg_release as release


def checked_crop(source, box):
    data=Path(source).read_bytes()
    import hashlib
    sha=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as image:
        if image.getexif().get(274,1)!=1 or image.width*image.height>100_000_000:
            raise ValueError('Unsupported image orientation or size')
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=image.width and 0<=y0<y1<=image.height):
            raise ValueError('Box must be inside original pixel dimensions')
        return sha, image.size, image.convert('RGB').crop(box)


def verify_freeze(frozen, expected, cache, training):
    if common.sha(frozen)!=expected:
        raise ValueError('Original evaluation freeze checksum mismatch')
    spec=json.loads(frozen.read_text())
    if spec['status']!='FROZEN_MMM_EVALUATION_PROTOCOL' or spec['gallery']!='pooled_gallery' or spec['support']!=10 or 17 not in spec['seeds'] or 'visual' not in spec['modalities']:
        raise ValueError('Unexpected evaluation protocol')
    for name,key in [('split.csv','split_sha256'),('embedding_profile.json','embedding_profile_sha256')]:
        if common.sha(cache/name)!=spec[key]:raise ValueError('Frozen cache fingerprint mismatch')
    for name in ('seed-17/visual_consistency/model.pt','seed-17/visual_consistency/pooled_gallery/support-10/symbol_embeddings.npz'):
        if common.sha(training/name)!=spec['training_files'][name]:raise ValueError('Frozen model or gallery changed')
    if common.sha(augmentation.__file__)!=spec['implementation'][augmentation.__name__]:raise ValueError('Frozen image encoder changed')
    return spec


def demonstrate(source, box, reviewer, evidence, output, retrieval, frozen_sha):
    source=Path(source).resolve(strict=True)
    if not reviewer.strip() or not evidence.strip():raise ValueError('Reviewer and source evidence required')
    sha,size,crop=checked_crop(source,box)
    suggestions=retrieval([crop])[0]
    output=release.fresh(output,source.parent)
    crop.save(output/'crop.png')
    record={'status':'MANUAL_SIGN_RETRIEVAL_DEMONSTRATION','training_approved':False,'canonical_observation':False,'partition':'unassigned','source_image':str(source),'source_sha256':sha,'source_dimensions':list(size),'bbox':list(box),'crop_sha256':common.sha(output/'crop.png'),'script':'Egyptian hieroglyphs','reviewer':reviewer,'source_evidence':evidence,'identity_status':'MODEL_SUGGESTED','suggestions':suggestions,'profile':retrieval.profile,'freeze_sha256':frozen_sha,'note':'Human-selected single-sign crop; closed-set suggestions only. Not a reviewed identity, rights approval, canonical observation or evaluation result.'}
    common.write_json(output/'demonstration.json',record)
    thumb=crop.copy();thumb.thumbnail((500,500));buf=io.BytesIO();thumb.save(buf,format='PNG')
    rows=''.join(f'<tr><td>{i}</td><td>{html.escape(r["symbol"])}</td><td>{r["cosine"]:.5f}</td></tr>' for i,r in enumerate(suggestions,1))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PictoGlyph · frozen retrieval demonstration</title><style>body{font:16px system-ui;color:#243e45;max-width:950px;margin:32px auto;padding:16px}img{max-width:100%;max-height:420px}td,th{padding:10px;border-bottom:1px solid #ccc;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>PictoGlyph · single-sign retrieval</h1><p>Human-selected Egyptian sign; suggestions only, not verified identification.</p><img alt="Selected sign" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'"><table><tr><th>Rank</th><th>Suggested symbol</th><th>Cosine</th></tr>'+rows+'</table><details><summary>Source evidence and model fingerprint</summary><pre>'+html.escape(json.dumps(record,indent=2))+'</pre></details>',encoding='utf-8')
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','cache','training','frozen','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--freeze-sha256',required=True);p.add_argument('--bbox',nargs=4,type=int,required=True);p.add_argument('--reviewer',required=True);p.add_argument('--source-evidence',required=True);p.add_argument('--confirm-egyptian-single-sign',action='store_true');p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if not a.confirm_egyptian_single_sign:p.error('Explicit human confirmation of a single Egyptian hieroglyph required')
    checked_crop(a.source,a.bbox)
    verify_freeze(a.frozen,a.freeze_sha256,a.cache,a.training)
    encoder=augmentation.FrozenImageEncoder({'model':screening.MODEL,'revision':screening.REVISION},a.device)
    retrieval=localisation.FrozenEgyptianRetrieval(a.cache,a.training,a.device,encoder)
    result=demonstrate(a.source,a.bbox,a.reviewer,a.source_evidence,a.output,retrieval,a.freeze_sha256)
    print(json.dumps({k:result[k] for k in ('status','bbox','suggestions','training_approved')},indent=2))


if __name__=='__main__':main()
