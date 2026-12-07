"""Flag unusual geometry for human review without changing the annotations."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pictoglyphml.experiments import geometry_analysis as g

NOTES = ['Fit Tukey 1.5-IQR fences on finite proposed training values only; flag training rows only. No test/validation outlier tuning.', 'Zero IQR or fewer than three finite values produces no fence. Missing values are counted, not replaced with zero.', 'Flags identify unusual geometry, not errors. Derived features may be correlated; the number of flags is not independent evidence.', 'Held lines remain held; their existing eligibility reasons are counted separately. No removal, reclassification, approval or split changes.', 'The numerical report does not read source image pixels. Optional local contact sheets require the frozen pilot and verified image bytes.']


def fences(values):
    """Calculate Tukey fences, preserving undefined cases explicitly."""
    valid = values[np.isfinite(values)]
    if len(valid)<3:
        return dict(finite_rows=len(valid),missing_rows=len(values)-len(valid),q1=None,q3=None,lower=None,upper=None,status='INSUFFICIENT_ROWS')
    q1,q3 = np.quantile(valid,[.25,.75])
    iqr = q3-q1
    return dict(finite_rows=len(valid),missing_rows=len(values)-len(valid),q1=float(q1),q3=float(q3),lower=float(q1-1.5*iqr) if iqr>0 else None,upper=float(q3+1.5*iqr) if iqr>0 else None,status='OK' if iqr>0 else 'ZERO_IQR')


def detect(rows,fields,level):
    """Return feature fences and source-linked flags for human investigation."""
    values = g.features.matrix(rows,fields)
    summaries, flags = [], [[] for _ in rows]
    for j,feature in enumerate(fields):
        vector = values[:,j]
        summary = fences(vector)
        low = high = 0
        if summary['status']=='OK':
            iqr = summary['q3']-summary['q1']
            for i,value in enumerate(vector):
                if not np.isfinite(value):
                    continue
                if value<summary['lower']:
                    flags[i].append((feature,'LOW',float((summary['lower']-value)/iqr)))
                    low += 1
                elif value>summary['upper']:
                    flags[i].append((feature,'HIGH',float((value-summary['upper'])/iqr)))
                    high += 1
        summaries.append(dict(feature=feature,**summary,low_flags=low,high_flags=high))
    candidates = []
    for row,items in zip(rows,flags):
        if items:
            candidates.append(dict(**g.identity(row,level),flag_count=len(items),max_fence_excess=max(item[2] for item in items),reasons='; '.join(f'{f}:{side}' for f,side,_ in items),review_decision=row.get('review_decision',''),review_status='NEEDS_HUMAN_REVIEW'))
    candidates.sort(key=lambda r:(-r['max_fence_excess'],-r['flag_count'],r['row_id']))
    return summaries,candidates,values


def run(spatial,partitions,output):
    """Export review candidates, feature distributions and held-line counts."""
    lines,groups,plan,hashes = g.load(spatial,partitions)
    raw = (Path(spatial)/'summary.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=hashes['spatial']['e05b_summary_sha256']:
        raise ValueError('Spatial summary changed')
    hashes['upstream'] = json.loads(raw)['input_hashes']
    details = {}
    with g.output_directory(output,(spatial,partitions)) as directory:
        charts = g.FigureCollection(directory)
        for level in ('sign','line'):
            rows = g.rows_for(lines,groups,plan,level)
            fields = g.features.VIF_FIELDS[level]
            summaries,candidates,values = detect(rows,fields,level)
            g.write_csv(directory/f'{level}_fences.csv',summaries,['feature','finite_rows','missing_rows','q1','q3','lower','upper','status','low_flags','high_flags'])
            g.write_csv(directory/f'{level}_candidates.csv',candidates,['row_id','line_id','image_sha256','difficulty','partition','flag_count','max_fence_excess','reasons','review_decision','review_status'])
            charts.bars(f'{level}_flags',f'{level.title()} feature outlier flags',list(fields),{'Below fence':[r['low_flags'] for r in summaries],'Above fence':[r['high_flags'] for r in summaries]},'Flagged observations','Counts overlap across features. Zero-IQR features have no fitted fence.',xlabel='Feature')
            charts.bars(f'{level}_missing',f'{level.title()} missing values',list(fields),{'Missing':[r['missing_rows'] for r in summaries]},'Rows','Missing values are not statistical outliers.',xlabel='Feature')
            for j,field in enumerate(fields):
                if np.isfinite(values[:,j]).any():
                    charts.boxplots(f'{level}_box_{field}',f'{level.title()} {field.replace("_"," ")}',{'Training':values[:,j]},field,'Review unusual observations in the candidate CSV; plotted whiskers are descriptive.')
            details[level] = dict(training_rows=len(rows),flagged_rows=len(candidates),flagged_image_groups=len({r['image_sha256'] for r in candidates}),fences=summaries)
        held = Counter(row['curriculum_status'] for key,row in lines.items() if plan[key]['partition']=='HOLD')
        g.write_csv(directory/'held_line_reasons.csv',[dict(reason=reason,lines=count) for reason,count in sorted(held.items())],['reason','lines'])
        if held:
            charts.bars('held_reasons','Existing held-line reasons',list(sorted(held)),{'Held lines':[held[k] for k in sorted(held)]},'Lines','Existing eligibility decisions; not newly flagged outliers.',xlabel='Reason')
        details['held_line_reasons'] = dict(held)
        return g.finish(directory,charts,'MEH_OUTLIER_REVIEW',hashes,NOTES,details,__file__)


def local_contact_sheet(source,pilot,image_root,output,limit=36):
    """Create a bounded local contact sheet using verified source pixels."""
    from PIL import Image, ImageDraw, ImageOps
    source,pilot,image_root = (Path(p).resolve(strict=True) for p in (source,pilot,image_root))
    if not 1<=limit<=48:
        raise ValueError('Contact sheet limit must be 1–48')
    raw = (source/'summary.json').read_bytes()
    summary = json.loads(raw)
    if summary.get('experiment')!='MEH_OUTLIER_REVIEW' or summary.get('trainingDataApproved') is not False or summary.get('databaseImportApproved') is not False:
        raise ValueError('Unexpected review source')
    candidate_data = (source/'sign_candidates.csv').read_bytes()
    if hashlib.sha256(candidate_data).hexdigest()!=summary['output_hashes']['sign_candidates.csv']:
        raise ValueError('Candidate checksum mismatch')
    candidates = list(csv.DictReader(io.StringIO(candidate_data.decode('utf-8'))))
    upstream = summary['input_hashes']['upstream']
    records = g.balance.read_stage(pilot,upstream)
    selected,counts = [],Counter()
    for row in candidates:
        if row['partition']!='train':
            raise ValueError('Unexpected non-training candidate')
        if counts[row['image_sha256']]>=3:
            continue
        selected.append(row)
        counts[row['image_sha256']]+=1
        if len(selected)>=limit:
            break
    if not selected:
        raise ValueError('No training sign candidates')
    sheet = Image.new('RGB',(900,220*((len(selected)+2)//3)), 'white')
    draw = ImageDraw.Draw(sheet)
    verified = set()
    metadata = []
    with g.output_directory(output,(source,pilot,image_root)) as directory:
        for index,row in enumerate(selected):
            record = records[row['row_id']]
            image = record['image']
            path = Path(image['path']).resolve(strict=True)
            if not path.is_relative_to(image_root) or image['sha256']!=row['image_sha256'] or image['orientation']!=1:
                raise ValueError('Candidate image identity or root mismatch')
            key = (path,image['sha256'])
            if key not in verified:
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=image['sha256']:
                        raise ValueError('Original image checksum mismatch')
                verified.add(key)
            box = record['box']
            with Image.open(path) as original:
                if original.size!=(image['width'],image['height']) or original.getexif().get(274,1)!=1:
                    raise ValueError('Original image dimensions or orientation changed')
                x1,y1,x2,y2 = box
                if not (0<=x1<x2<=original.width and 0<=y1<y2<=original.height):
                    raise ValueError('Invalid crop bounds')
                crop = ImageOps.contain(original.crop(box).convert('RGB'),(270,160))
                x,y = (index%3)*300,(index//3)*220
                sheet.paste(crop,(x+(300-crop.width)//2,y+4))
                draw.text((x+8,y+170),f'{index+1}. {row["row_id"][:16]}',fill='black')
                draw.text((x+8,y+188),f'Flags: {row["flag_count"]} | {row["difficulty"]}',fill='black')
            metadata.append(dict(index=index+1,row_id=row['row_id'],image_sha256=image['sha256'],box=box,reasons=row['reasons']))
        sheet.save(directory/'contact_sheet.png')
        (directory/'summary.json').write_text(json.dumps(dict(source_summary_sha256=hashlib.sha256(raw).hexdigest(),stage_sha256=upstream['stage_sha256'],selected=metadata,trainingDataApproved=False,databaseImportApproved=False,limitations=['Local review only; do not distribute source-derived crops without checking rights. Crops use the original assumed coordinate convention.'],output_hashes={'contact_sheet.png':hashlib.sha256((directory/'contact_sheet.png').read_bytes()).hexdigest()}),indent=2),encoding='utf-8')


def main():
    """Generate numeric review results or a local-only contact sheet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial',type=Path,default=g.curriculum.EXPERIMENTS/'e05b-spatial-complexity-v1')
    parser.add_argument('--partitions',type=Path,default=g.curriculum.EXPERIMENTS/'e06a-dataset-partitioning-v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--contact-sheet-source',type=Path)
    parser.add_argument('--pilot',type=Path)
    parser.add_argument('--image-root',type=Path)
    args = parser.parse_args()
    if args.contact_sheet_source:
        if not args.pilot or not args.image_root:
            parser.error('Contact sheet requires --pilot and --image-root')
        local_contact_sheet(args.contact_sheet_source,args.pilot,args.image_root,args.output)
    else:
        print(json.dumps(run(args.spatial,args.partitions,args.output),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
