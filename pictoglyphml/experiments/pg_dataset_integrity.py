"""Read-only exact split checks and bounded perceptual duplicate candidate audit."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
from PIL import Image

from .pg_final_error_analysis import read_csv, sha, write_csv, write_json, label


class Locator:
    def __init__(self, root):
        self.root=Path(root).resolve(strict=True)
        self.roots=[self.root]+[p for p in (self.root/'scripts'/'egyptian-mmm'/'extracted',self.root/'scripts'/'mmm-hieroglyphs'/'extracted') if p.is_dir()]
        self.index=None
        self.hashes={}

    def verify(self, paths, expected):
        for path in sorted(set(paths)):
            p=path.resolve()
            if not p.is_relative_to(self.root) or not p.is_file():continue
            if p not in self.hashes:self.hashes[p]=sha(p)
            if self.hashes[p]==expected:return p
        return None

    def locate(self,row):
        value=row.get('relative_path') or row.get('image_path') or row.get('path')
        if not value:raise ValueError('Missing path')
        path=Path(value.replace('\\','/'))
        if '..' in path.parts:raise ValueError('Unsafe path')
        found=self.verify([path] if path.is_absolute() else [root/path for root in self.roots],row['sha256'])
        if found:return found
        if self.index is None:
            self.index=defaultdict(list)
            for root in self.roots[1:]:
                for p in root.rglob('*'):
                    if p.is_file():self.index[p.name].append(p)
        found=self.verify(self.index.get(path.name,[]),row['sha256'])
        if found:return found
        raise ValueError(f'Cannot find checksum-matched image: {value}')


def image_fingerprints(path):
    with Image.open(path) as image:
        if image.width*image.height>100_000_000 or image.getexif().get(274,1)!=1:raise ValueError('Image too large or orientation not 1')
        rgb=image.convert('RGB'); gray=rgb.convert('L'); small=np.asarray(gray.resize((9,8),Image.Resampling.LANCZOS)); dhash=int(''.join('1' if v else '0' for v in (small[:,1:]>small[:,:-1]).ravel()),2)
        import hashlib
        digest=hashlib.sha256(f'{rgb.width}x{rgb.height}:RGB:'.encode()+rgb.tobytes()).hexdigest()
        return dhash,digest,rgb.width,rgb.height,float(np.asarray(gray).std())


def audit(cache, root, output, limit=1000, seed=2026, max_distance=3):
    if limit<0 or not 0<=max_distance<=64:raise ValueError('Invalid audit settings')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);rows=[r for r in read_csv(Path(cache)/'split.csv') if r['benchmark_status']=='ELIGIBLE']
    partitions=('reference','validation','test'); conflicts=[]
    for field in ('sha256','source_document','document_component'):
        values=defaultdict(set)
        for r in rows:values[r[field]].add(r['partition'])
        for v,p in values.items():
            if not v or len(p)>1:conflicts.append(dict(field=field,value=v,partitions=';'.join(sorted(p))))
    write_csv(output/'split_conflicts.csv',conflicts,['field','value','partitions'])
    locator=Locator(root) if limit else None; samples=[]; failures=[]; selected={}; rng=random.Random(seed)
    for part in partitions:
        cohort=sorted((r for r in rows if r['partition']==part),key=lambda r:r['sha256']); subset=rng.sample(cohort,min(limit,len(cohort)));selected[part]=len(subset)
        for r in subset:
            try:
                path=locator.locate(r); dh,pixel,w,h,contrast=image_fingerprints(path)
                samples.append(dict(partition=part,sha256=r['sha256'],symbol=label(r),path=str(path.relative_to(locator.root)),dhash=f'{dh:016x}',pixel_sha256=pixel,width=w,height=h,contrast_std=contrast))
            except (OSError,ValueError) as exc:failures.append(dict(partition=part,sha256=r['sha256'],reason=str(exc)))
        print(f'Integrity audit {part}: {len(subset)} attempted',flush=True)
    candidates=[]; total_pairs=0; pair_counts={}
    for i,a in enumerate(partitions):
        left=[r for r in samples if r['partition']==a]
        for b in partitions[i+1:]:
            right=[r for r in samples if r['partition']==b]; total_pairs+=len(left)*len(right); count=0
            for x in left:
                v=int(x['dhash'],16)
                for y in right:
                    exact=x['pixel_sha256']==y['pixel_sha256'];distance=(v^int(y['dhash'],16)).bit_count()
                    if exact or distance<=max_distance:
                        count+=1
                        candidates.append(dict(left_partition=a,right_partition=b,left_sha256=x['sha256'],right_sha256=y['sha256'],left_symbol=x['symbol'],right_symbol=y['symbol'],left_path=x['path'],right_path=y['path'],hamming_distance=distance,decoded_rgb_exact=exact,low_contrast=min(x['contrast_std'],y['contrast_std'])<5))
            pair_counts[f'{a}:{b}']=count
    write_csv(output/'sampled_images.csv',samples,['partition','sha256','symbol','path','dhash','pixel_sha256','width','height','contrast_std']);write_csv(output/'image_failures.csv',failures,['partition','sha256','reason']);write_csv(output/'near_duplicate_candidates.csv',candidates,['left_partition','right_partition','left_sha256','right_sha256','left_symbol','right_symbol','left_path','right_path','hamming_distance','decoded_rgb_exact','low_contrast'])
    result={'status':'POST_HOC_INTEGRITY_AUDIT','split_sha256':sha(Path(cache)/'split.csv'),'eligible_rows':len(rows),'partition_counts':dict(Counter(r['partition'] for r in rows)),'cross_partition_or_missing_key_conflicts':len(conflicts),'repeated_eligible_sha256':len(rows)-len({r['sha256'] for r in rows}),'selected':selected,'decoded':dict(Counter(r['partition'] for r in samples)),'failures':len(failures),'compared_pairs':total_pairs,'candidate_pairs':pair_counts,'decoded_rgb_exact_pairs':sum(r['decoded_rgb_exact'] for r in candidates),'seed':seed,'sample_limit':limit,'max_dhash_distance':max_distance,'notes':['Manifest exact-key audit is exhaustive for eligible rows; image audit is sampled and checksum verified.','dHash candidates require visual review; identical glyph shapes need not be duplicates. Decoded RGB equality is pixel identity, not proof of physical artefact identity.','No exclusions or model changes applied. No new model scoring.']};write_json(output/'summary.json',result);return result
