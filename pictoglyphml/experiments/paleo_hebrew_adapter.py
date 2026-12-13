"""Stage Paleo-Hebrew annotations and a checksum-based image reconstruction plan."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from PIL import Image
from pictoglyphml.experiments.inventory_common import new_output, finish, digest, write_csv
from pictoglyphml.experiments.research_source_common import acquisition_snapshot, read_jsonl, write_jsonl, source_id, recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection

REPO='mr3vial/paleo-hebrew-seals-unambiguous-v2'
NAMESPACE='paleo-hebrew:seals-v2:source-character'


def stage(rows_by_split):
    """Keep declared source boxes and characters separate from verified image evidence."""
    images=[]; observations=[]; issues=[]; catalogue={}; seen=set(); groups=defaultdict(set); hashes=defaultdict(set)
    for split,rows in rows_by_split.items():
        for index,row in enumerate(rows):
            uid=source_id(row['uid']); rid=source_id(row['row_id']); key=(split,uid)
            if key in seen: raise ValueError(f'Duplicate UID in {split}: {uid}')
            seen.add(key); groups[rid].add(split)
            sha=row.get('image_sha256'); url=row.get('source_url'); gt=row['gt']; chars=gt['chars']; boxes=gt['bboxes']
            reasons=[]
            if not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha): reasons.append('INVALID_DECLARED_SHA256')
            else: hashes[sha].add(split)
            parsed=urlsplit(url or '')
            if parsed.scheme!='https' or not parsed.hostname or parsed.username or parsed.password: reasons.append('SOURCE_URL_REQUIRES_REVIEW')
            if row.get('split')!=split: reasons.append('SPLIT_LABEL_MISMATCH')
            if not isinstance(chars,list) or not isinstance(boxes,list) or len(chars)!=len(boxes): reasons.append('CHAR_BOX_COUNT_MISMATCH')
            images.append(dict(uid=uid,row_id=rid,source_split=split,source_row=index,filename=row.get('file_name'),source_url=url,source_declared_image_sha256=sha,width=row.get('width'),height=row.get('height'),source_record=row,problems=reasons))
            if reasons: issues.extend((split,uid,r) for r in reasons)
            if 'CHAR_BOX_COUNT_MISMATCH' in reasons: continue
            for j,(char,box) in enumerate(zip(chars,boxes)):
                if not isinstance(char,str) or not char.strip(): issues.append((split,uid,'INVALID_SOURCE_CHARACTER')); continue
                if not isinstance(box,list) or len(box)!=4 or any(type(v) is not int for v in box): issues.append((split,uid,'INVALID_RAW_BOX')); continue
                catalogue.setdefault(char,dict(namespace=NAMESPACE,sign_id=char,script='Paleo-Hebrew',language='Hebrew',catalogue_role='OBSERVED_SOURCE_LABEL_NOT_COMPLETE_SIGN_LIST'))
                observations.append(dict(namespace=NAMESPACE,sign_id=char,observation_id=f'{split}:{uid}:{j}',source='Paleo-Hebrew seals v2',source_split=split,source_row=index,uid=uid,artefact_ids=[rid],evidence_type='SOURCE_CHARACTER_ANNOTATION',identity_status='EXACT_SOURCE_LABEL',source_declared_image_sha256=sha,image_sha256=None,source_bbox_raw=box,coordinate_convention='UNVERIFIED_SOURCE_CONVENTION'))
    shared_rows={r for r,s in groups.items() if len(s)>1}; shared_hashes={h for h,s in hashes.items() if len(s)>1}
    for im in images:
        if im['row_id'] in shared_rows: im['problems'].append('ROW_ID_CROSSES_SPLITS')
        if im['source_declared_image_sha256'] in shared_hashes: im['problems'].append('DECLARED_HASH_CROSSES_SPLITS')
    return list(catalogue.values()),observations,images,issues,shared_rows,shared_hashes


def verify_local_images(images,root):
    """Match supplied originals by exact SHA-256, never by basename alone."""
    root=Path(root).resolve(strict=True); wanted={im['source_declared_image_sha256'] for im in images}; found={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root) or p.suffix.lower() not in {'.jpg','.jpeg','.png','.webp','.tif','.tiff'}: continue
        sha=digest(p)
        if sha in wanted and sha not in found:
            with Image.open(p) as im:
                if im.width*im.height>100_000_000: raise ValueError('Image safety limit exceeded')
                size=im.size; im.verify()
            found[sha]=(str(p),size)
    for row in images:
        sha=row['source_declared_image_sha256']; hit=found.get(sha)
        if hit and hit[1]==(row['width'],row['height']): row.update(image_path=hit[0],image_sha256=sha,image_status='EXACT_BYTES_AND_DIMENSIONS_MATCH')
        else: row.update(image_path=None,image_sha256=None,image_status='LOCAL_IMAGE_MISSING_OR_DIMENSIONS_DIFFER')


def analyse(source,output,local_images=None):
    """Produce a reconstruction plan and optionally match existing local originals."""
    source=Path(source).resolve(strict=True); manifest,paths,hashes=acquisition_snapshot(source,repository=REPO)
    cat,obs,images,issues,shared_rows,shared_hashes=stage({s:read_jsonl(paths[f'{s}/metadata.jsonl']) for s in ('train','validation')})
    if local_images: verify_local_images(images,local_images)
    else:
        for im in images: im.update(image_path=None,image_sha256=None,image_status='NOT_ACQUIRED')
    by_uid={(im['source_split'],im['uid']):im for im in images}
    for row in obs:
        im=by_uid[row['source_split'],row['uid']]; row['image_sha256']=im['image_sha256']; row['image_status']=im['image_status']; row['image_path']=im['image_path']
    output=new_output(output,source,local_images)
    write_jsonl(output/'catalogue.jsonl',cat);write_jsonl(output/'observations.jsonl',obs);write_jsonl(output/'images.jsonl',images)
    write_csv(output/'reconstruction_plan.csv',['split','uid','row_id','source_url','expected_sha256','image_status','review_reasons'],((r['source_split'],r['uid'],r['row_id'],r['source_url'],r['source_declared_image_sha256'],r['image_status'],';'.join(r['problems'])) for r in images))
    write_csv(output/'issues.csv',['split','uid','reason'],issues)
    counts=Counter(r['source_split'] for r in images); freq=Counter(r['sign_id'] for r in obs); top=freq.most_common(30)
    f=FigureCollection(output);f.bars('source_splits','Publisher metadata partitions',list(counts),{'Records':list(counts.values())});f.bars('label_frequency','Observed source characters',[k for k,v in top],{'Annotations':[v for k,v in top]})
    recheck(source,hashes)
    return finish(output,f,'Paleo-Hebrew reconstruction plan',['No source URL fetched and no publisher script executed. Local originals can be matched by exact checksum and dimensions. Source box convention and rights require separate verification.','Observed source characters are not a complete authoritative alphabet. Row ID and declared hash split overlap are checked; no partitions changed.'],dict(schema_version=1,source=str(source),inputs=hashes,declared_licence=manifest.get('declared_licence'),catalogue_entries=len(cat),observations=len(obs),image_records=len(images),image_status=dict(Counter(r['image_status'] for r in images)),shared_row_ids=len(shared_rows),shared_declared_hashes=len(shared_hashes),issues=len(issues),code_sha256=digest(__file__)))


def main():
    """Stage the pinned v2 snapshot, optionally using a local image directory."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-images',type=Path);a=p.parse_args();analyse(a.source,a.output,a.local_images)


if __name__=='__main__':
    main()
