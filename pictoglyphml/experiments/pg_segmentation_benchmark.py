"""Compare deterministic sign proposal methods on source-page-disjoint MEH annotations."""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from . import pg_observations as o
from . import pg_research_common as c

METHODS = ('global_components', 'adaptive_components', 'adaptive_closed', 'adaptive_projection')
LIMIT = 3000


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def source_pages(manifest, root):
    root = Path(root).resolve(strict=True)
    groups = defaultdict(list)
    for row in c.read_csv(manifest):
        if row.get('level') == 'sign':
            groups[row['image_sha256']].append(row)
    pages, issues = [], []
    for checksum, rows in sorted(groups.items()):
        try:
            if any(row.get('partition', '').lower() == 'test' for row in rows):
                raise ValueError('Reserved source test page')
            if not checksum or len(checksum) != 64:
                raise ValueError('Missing or invalid source hash')
            paths = {Path(row['image_path']) for row in rows}
            resolved = {(path if path.is_absolute() else root / path).resolve(strict=True) for path in paths}
            if any(not path.is_relative_to(root) or not path.is_file() or c.sha(path) != checksum for path in resolved):
                raise ValueError('Source path or checksum mismatch')
            dimensions = {(int(row['width']), int(row['height']), row['orientation']) for row in rows}
            if len(dimensions) != 1:
                raise ValueError('Conflicting dimensions or orientation')
            width, height, orientation = dimensions.pop()
            path = sorted(resolved)[0]
            with Image.open(path) as image:
                if image.size != (width, height) or orientation != '1' or image.getexif().get(274, 1) != 1 or width * height > 25_000_000:
                    raise ValueError('Invalid image geometry or pixel cap')
                image.load()
            truth, ignore = set(), set()
            invalid = 0
            for row in rows:
                box = o.box(row)
                if box is None:
                    invalid += 1; continue
                if row.get('status') == 'SOURCE_PROVIDED_UNVERIFIED':
                    truth.add(tuple(box))
                else:
                    ignore.add(tuple(box))
            if invalid:
                raise ValueError(f'{invalid} non-localisable annotations; page excluded rather than counting ambiguous false positives')
            truth -= ignore
            if not truth:
                raise ValueError('No unambiguous source boxes')
            keys = {row.get('split_group', '').strip() for row in rows}
            if '' in keys or not keys:
                raise ValueError('Missing source group')
            pages.append({'sha256': checksum, 'path': str(path), 'groups': sorted(keys), 'truth': sorted(truth), 'ignore': sorted(ignore), 'size': [width, height], 'source_rows': len(rows)})
        except (ValueError, OSError, KeyError) as exc:
            issues.append({'sha256': checksum, 'rows': len(rows), 'reason': str(exc)})
    return pages, issues


def split_pages(pages, seed=2026, fraction=.3):
    if not 0 < fraction < 1:
        raise ValueError('Invalid evaluation fraction')
    components = []
    for page in sorted(pages, key=lambda row: row['sha256']):
        keys = set(page['groups']); members = [page]; remaining = []
        for group_keys, group_pages in components:
            if keys & group_keys:
                keys.update(group_keys); members.extend(group_pages)
            else:
                remaining.append((group_keys, group_pages))
        components = remaining + [(keys, members)]
    if len(components) < 2:
        raise ValueError('Need at least two independent source components')
    random.Random(seed).shuffle(components)
    count = min(len(components)-1, max(1, round(len(components)*fraction)))
    return [page for _, members in components[count:] for page in members], [page for _, members in components[:count] for page in members]


def foreground(image, adaptive):
    gray = np.asarray(image.convert('L'), dtype=np.float32)
    border = np.concatenate([gray[0], gray[-1], gray[:,0], gray[:,-1]])
    if np.median(border) < 127.5:
        gray = 255-gray
    if adaptive:
        local = ndi.gaussian_filter(gray, sigma=max(2., min(gray.shape)/60))
        return gray < local-12
    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(float)
    w = np.cumsum(hist); s = np.cumsum(hist*np.arange(256)); total = w[-1]
    denom = w*(total-w); variance = np.divide((s[-1]*w-s*total)**2, denom, out=np.zeros(256), where=denom>0)
    if not variance.any():
        return np.zeros(gray.shape, bool)
    return gray <= int(np.argmax(variance))


def components(mask):
    labels, _ = ndi.label(mask, structure=np.ones((3,3), dtype=int))
    return [(xs.start, ys.start, xs.stop, ys.stop) for ys, xs in (item for item in ndi.find_objects(labels) if item is not None)]


def runs(mask):
    padded = np.pad(np.asarray(mask, dtype=np.int8), (1,1))
    change = np.flatnonzero(np.diff(padded))
    return list(zip(change[::2], change[1::2]))


def proposals(image, method):
    if method not in METHODS:
        raise ValueError('Unknown method')
    mask = foreground(image, method != 'global_components')
    if method == 'adaptive_closed':
        mask = ndi.binary_closing(mask, structure=np.ones((3,3), bool))
    if method == 'adaptive_projection':
        boxes = [(int(x1), int(y1), int(x2), int(y2)) for y1,y2 in runs(mask.any(1)) for x1,x2 in runs(mask[y1:y2].any(0))]
    else:
        boxes = components(mask)
    width, height = image.size
    boxes = sorted({(max(0,x1-1),max(0,y1-1),min(width,x2+1),min(height,y2+1)) for x1,y1,x2,y2 in boxes if x2-x1>=2 and y2-y1>=2 and (x2-x1)*(y2-y1)>=9 and (x2-x1)*(y2-y1)<.5*width*height})
    return boxes[:LIMIT], max(0,len(boxes)-LIMIT)


def overlap(boxes, truth):
    a = np.asarray(boxes, dtype=float).reshape(-1,4); b = np.asarray(truth, dtype=float).reshape(-1,4)
    inter = np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    aa = (a[:,2:]-a[:,:2]).prod(1)[:,None]; bb = (b[:,2:]-b[:,:2]).prod(1)[None,:]
    return inter / np.maximum(aa+bb-inter, 1e-12), inter/np.maximum(aa,1e-12), inter/np.maximum(bb,1e-12)


def counts(pred, truth, ignored, threshold):
    ious, pred_coverage, truth_coverage = overlap(pred, truth)
    matches = maximum_bipartite_matching(csr_matrix(ious>=threshold), perm_type='column') if pred and truth else np.full(len(pred),-1,dtype=int)
    selected = np.flatnonzero(matches>=0)
    ignore = np.zeros(len(pred),bool)
    if ignored:
        _, cover, _ = overlap(pred,ignored); ignore = cover.max(1)>=.5
    ignore[selected] = False
    tp = len(selected); fp = len(pred)-tp-int(ignore.sum()); fn = len(truth)-tp
    return {'tp':tp,'fp':fp,'fn':fn,'ignored_predictions':int(ignore.sum()),'matched_iou_sum':float(ious[selected,matches[selected]].sum()),'merged_proposals':int(((truth_coverage>=.5).sum(1)>=2).sum()),'fragmented_truth':int((((pred_coverage>=.5)&(truth_coverage>=.15)).sum(0)>=2).sum())}


def metrics(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    tp,fp,fn = (total[key] for key in ('tp','fp','fn'))
    return dict(total, precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0., f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., mean_matched_iou=total['matched_iou_sum']/tp if tp else None)


def panel(image, boxes, color):
    copy = image.convert('RGB'); draw = ImageDraw.Draw(copy)
    for x1,y1,x2,y2 in boxes:
        draw.rectangle((x1,y1,x2-1,y2-1), outline=color, width=max(1,round(min(image.size)/500)))
    copy.thumbnail((850,850)); return copy


def run(manifest, root, output, seed=2026):
    pages, issues = source_pages(manifest,root)
    dev, evaluation = split_pages(pages,seed)
    output = Path(output); output.mkdir(parents=True,exist_ok=False); (output/'previews').mkdir()
    write_csv(output/'excluded_pages.csv',issues,['sha256','rows','reason'])
    split = [{'sha256':page['sha256'],'partition':part,'groups':page['groups'],'source_rows':page['source_rows'],'reference_boxes':len(page['truth']),'ignored_boxes':len(page['ignore'])} for part, group in [('development',dev),('evaluation',evaluation)] for page in group]
    c.write_json(output/'split.json',split)
    rows, gallery, predictions = [], [], []
    def process(group, part, methods):
        collected = defaultdict(list)
        for idx,page in enumerate(group):
            if c.sha(page['path']) != page['sha256']:
                raise ValueError('Source changed after split')
            with Image.open(page['path']) as source:
                image = source.convert('RGB')
            for method in methods:
                boxes,truncated = proposals(image,method)
                predictions.append({'sha256':page['sha256'],'partition':part,'method':method,'boxes':boxes,'truncated':truncated})
                for threshold in (.5,.75):
                    result = counts(boxes,page['truth'],page['ignore'],threshold)
                    collected[method,threshold].append(result)
                    rows.append(dict(partition=part,method=method,sha256=page['sha256'],iou_threshold=threshold,proposals=len(boxes),truncated=truncated,**result))
                if idx<4:
                    left,right = panel(image,page['truth'],'#168550'),panel(image,boxes,'#b65a36')
                    name = f'{part}-{idx}-{method}.png'; canvas=Image.new('RGB',(left.width+right.width,max(left.height,right.height)),'white'); canvas.paste(left,(0,0));canvas.paste(right,(left.width,0));canvas.save(output/'previews'/name)
                    gallery.append((part,method,name,len(page['truth']),len(boxes)))
            print(f'{part} page {idx+1}/{len(group)}',flush=True)
        return {method:{str(threshold):metrics(collected[method,threshold]) for threshold in (.5,.75)} for method in methods}
    development = process(dev,'development',METHODS)
    winner = max(METHODS,key=lambda method:development[method]['0.5']['f1'])
    frozen = {'winner':winner,'selection_rule':'max development micro F1 at IoU 0.5; ties fixed method order','manifest_sha256':c.sha(manifest),'split_sha256':c.sha(output/'split.json'),'implementation_sha256':c.sha(__file__),'development':development}
    c.write_json(output/'selection.json',frozen)
    held = process(evaluation,'evaluation',[winner])
    write_csv(output/'per_page.csv',rows,list(rows[0]))
    with (output/'proposals.jsonl').open('x',encoding='utf-8') as stream:
        for record in predictions: stream.write(json.dumps(record)+'\n')
    result = {'status':'SOURCE_ANNOTATION_SEGMENTATION_PILOT','training_approved':False,'pages':len(pages),'excluded_pages':len(issues),'development_pages':len(dev),'evaluation_pages':len(evaluation),'winner':winner,'development':development,'evaluation':held,'selection_sha256':c.sha(output/'selection.json'),'notes':['Source boxes are unverified, not expert ground truth; no artefact independence claimed.','Valid review-required boxes are ignored unless matched to a definite source box; pages with invalid coordinates are excluded. Identical annotation boxes are deduplicated.','Precision/recall use maximum-cardinality one-to-one matching; mean matched IoU reflects that matching, not maximum total IoU. Merge/fragment counts are descriptive overlap heuristics.','Only the selected method is evaluated on the separate page components. This is not independent validation of museum segmentation. No model training or reserved test scoring.']}
    c.write_json(output/'summary.json',result)
    cards=''.join(f'<section><h3>{html.escape(part)} — {html.escape(method)}</h3><p>Source boxes: {n} | Proposals: {m}. Left: source annotations; right: generated.</p><img src="previews/{name}" loading="lazy"></section>' for part,method,name,n,m in gallery)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PictoGlyph segmentation benchmark</title><style>body{font:16px system-ui;background:#f1f0eb;color:#293e41;max-width:1200px;margin:auto;padding:20px}section,pre{background:white;padding:15px;border-radius:8px;margin:16px 0}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>MEH segmentation benchmark</h1><pre>'+html.escape(json.dumps(result,indent=2))+'</pre>'+cards,encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--image-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args(); print(json.dumps(run(args.manifest,args.image_root,args.output,args.seed),indent=2))


if __name__=='__main__': main()
