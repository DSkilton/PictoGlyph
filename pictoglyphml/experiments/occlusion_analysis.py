"""Checksum-verified pixel occlusion of frozen retrieval decisions, development only."""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import research_common as c
from . import multiple_prototypes as p
from pictoglyphml.analysis import embedding_analysis as b
from . import image_augmentation as a
from . import explainability as e
from . import research_analysis as r


def choose_queries(data,ranks,limit,seed):
    counts=Counter(data.labels[:data.n]); labels=data.labels; groups=defaultdict(list)
    for j,rank in enumerate(ranks):
        if rank>0:groups[e.bucket(counts[labels[data.n+j]]),rank==1].append(data.n+j)
    rng=np.random.default_rng(seed)
    queues=[rng.permutation(ids).tolist() for _,ids in sorted(groups.items())]; selected=[]
    while len(selected)<limit and any(queues):
        for queue in queues:
            if queue and len(selected)<limit:selected.append(queue.pop())
    return selected


def windows(width,height,grid):
    if min(width,height,grid)<1:raise ValueError('Invalid image geometry')
    nx,ny=min(width,grid),min(height,grid)
    xs=np.linspace(0,width,nx+1,dtype=int); ys=np.linspace(0,height,ny+1,dtype=int)
    return [(int(xs[x]),int(ys[y]),int(xs[x+1]),int(ys[y+1])) for y in range(ny) for x in range(nx)]


def masked_images(image,boxes,method):
    arr=np.asarray(image.convert('RGB'),dtype=np.uint8); border=np.concatenate([arr[0],arr[-1],arr[:,0],arr[:,-1]])
    fill=np.median(border,axis=0).astype(np.uint8) if method=='border_median' else np.array([127,127,127],dtype=np.uint8)
    for x0,y0,x1,y1 in boxes:
        out=arr.copy();out[y0:y1,x0:x1]=fill;yield Image.fromarray(out)


def heatmap(image,boxes,deltas,path,scale):
    overlay=Image.new('RGBA',image.size); draw=ImageDraw.Draw(overlay)
    for (x0,y0,x1,y1),value in zip(boxes,deltas):
        alpha=int(190*min(1,abs(value)/max(scale,1e-9)));color=(189,52,45,alpha) if value>0 else (38,100,170,alpha)
        draw.rectangle((x0,y0,x1-1,y1-1),fill=color)
    base=Image.alpha_composite(image.convert('RGBA'),overlay).convert('RGB');base.thumbnail((500,500));base.save(path)


def rank_for(scores,target):
    return int((scores>=scores[target]-1e-7).sum())


def run(data,args,encoder=None):
    if args.limit<1 or args.grid<2 or args.batch_size<1 or args.support<1:raise ValueError('Invalid occlusion settings')
    supports,matrices,previous,hashes=p.verify_inputs(data,args.training,[args.seed],[args.support]);gallery='original_gallery'
    common=[i for i,s in enumerate(data.classes) if s in json.loads((args.training/'configuration.json').read_text())['common_cohort_classes']]
    groups=[(j,None,supports[args.seed][j][:args.support]) for j in range(len(data.classes))]; checkpoint=args.training/f'seed-{args.seed}'/'fused_consistency'/'model.pt'
    model=e.load_model(data,checkpoint);z=torch.as_tensor(matrices[args.seed,'fused',gallery],device=data.device);scores,proto=p.score_groups(data,z,groups);p.verify_baseline(p.evaluate(data,scores,common),previous,args.seed,'fused',gallery,args.support)
    y=data.y[data.n:];ranks=e.ranks(scores,y).cpu().numpy();rivals=e.fixed_rivals(scores,y);selected=choose_queries(data,ranks,args.limit,args.selection_seed)
    if not selected:raise ValueError('No supported queries selected')
    args.output.mkdir(parents=True,exist_ok=False);locator=b.PreviewLocator(args.image_root);encoder=encoder if encoder is not None else a.FrozenImageEncoder(data.info,data.device)
    if args.random_control:
        c.seed_all(args.selection_seed);random_model=e.load_model(data,checkpoint)
        for module in random_model.modules():
            if isinstance(module,torch.nn.Linear):module.reset_parameters()
        random_z=e.encode(random_model,data.x,data.m,args.batch_size);_,random_proto=p.score_groups(data,random_z,groups)
    else:random_model=None
    summary=[];details=[];manifest=[];failures=[];baseline_audit=[];labels=data.labels
    skip_unreproduced=getattr(args,'skip_unreproduced',False)
    for i in selected:
        source=data.rows[i];j=i-data.n;target=int(y[j]);rival=int(rivals[j]);md=data.m[i:i+1];name=f'row-{i}';folder=args.output/name;folder.mkdir()
        try:
            path=locator.locate_preview(source)
            with Image.open(path) as im:
                if im.width*im.height>100_000_000 or im.getexif().get(274,1)!=1:raise ValueError('Unsupported source orientation or size')
                image=im.convert('RGB')
        except (ValueError,OSError) as exc:
            failures.append(dict(row=i,sha256=source['sha256'],error=str(exc)));continue
        original=torch.as_tensor(encoder([image]),device=data.device,dtype=torch.float32);original=torch.nn.functional.normalize(original,dim=1)
        agreement=float((original[0]*data.x[i]).sum())
        if not np.isfinite(agreement) or agreement<.99:
            baseline_audit.append(dict(row=i,sha256=source['sha256'],symbol=labels[i],cached_cosine=agreement,max_score_error=None,cached_rank=int(ranks[j]),reencoded_rank=None,cached_margin=float(scores[j,target]-scores[j,rival]),reencoded_margin=None,status='CACHE_COSINE_MISMATCH'))
            r.csv_out(args.output/'baseline_verification.csv',baseline_audit)
            raise ValueError(f'Original cache cosine mismatch row {i}: {agreement}; stop, do not compare incompatible preprocessing')
        orig_z=e.encode(model,original,md,args.batch_size);original_scores=(orig_z@proto.T)[0];baseline=scores[j]
        score_error=float((original_scores-baseline).abs().max());reencoded_rank=rank_for(original_scores,target)
        score_ok=bool(torch.allclose(original_scores,baseline,atol=.005,rtol=0));rank_ok=reencoded_rank==int(ranks[j])
        status='VERIFIED' if score_ok and rank_ok else 'SCORE_AND_RANK_MISMATCH' if not score_ok and not rank_ok else 'SCORE_MISMATCH' if not score_ok else 'RANK_MISMATCH'
        baseline_audit.append(dict(row=i,sha256=source['sha256'],symbol=labels[i],cached_cosine=agreement,max_score_error=score_error,cached_rank=int(ranks[j]),reencoded_rank=reencoded_rank,cached_margin=float(baseline[target]-baseline[rival]),reencoded_margin=float(original_scores[target]-original_scores[rival]),status=status))
        r.csv_out(args.output/'baseline_verification.csv',baseline_audit)
        if status!='VERIFIED':
            message=f'Re-encoded baseline scores/rank mismatch row {i}: {status}, cosine={agreement:.8f}, max_score_error={score_error:.8f}, cached_rank={int(ranks[j])}, reencoded_rank={reencoded_rank}'
            failures.append(dict(row=i,sha256=source['sha256'],error=message));r.csv_out(args.output/'image_failures.csv',failures)
            if not skip_unreproduced:raise ValueError(message)
            print(f'EXCLUDED: {message}',flush=True);continue
        orig_margin=float(original_scores[target]-original_scores[rival]);boxes=windows(*image.size,args.grid);preview=image.copy();preview.thumbnail((500,500));preview.save(folder/'original.png')
        maps={};control={}
        for method in ('border_median','neutral_gray'):
            vectors=[]
            for start in range(0,len(boxes),args.batch_size):vectors.append(encoder(list(masked_images(image,boxes[start:start+args.batch_size],method))))
            pixels=torch.as_tensor(a.normalise(np.concatenate(vectors)),device=data.device);learned=e.encode(model,pixels,md.expand(len(pixels),-1),args.batch_size);masked=learned@proto.T
            margins=masked[:,target]-masked[:,rival];delta=orig_margin-margins.cpu().numpy();maps[method]=delta
            if random_model is not None:
                random_orig=e.encode(random_model,original,md,args.batch_size)@random_proto.T;random_mask=e.encode(random_model,pixels,md.expand(len(pixels),-1),args.batch_size)@random_proto.T
                control[method]=float(random_orig[0,target]-random_orig[0,rival])-(random_mask[:,target]-random_mask[:,rival]).cpu().numpy()
            for k,box in enumerate(boxes):
                values=masked[k];details.append(dict(row=i,sha256=source['sha256'],symbol=labels[i],rival=data.classes[rival],mask=method,patch=k,x0=box[0],y0=box[1],x1=box[2],y1=box[3],unmasked_margin=orig_margin,masked_margin=float(margins[k]),margin_drop=float(delta[k]),masked_rank=rank_for(values,target),random_head_margin_drop=None if random_model is None else float(control[method][k])))
        scale=max(float(np.max(np.abs(v))) for v in maps.values())
        for method,delta in maps.items():heatmap(image,boxes,delta,folder/(method+'.png'),scale)
        if control:
            random_scale=max(float(np.max(np.abs(v))) for v in control.values())
            for method,delta in control.items():heatmap(image,boxes,delta,folder/('random_'+method+'.png'),random_scale)
        def correlation(x,y):
            return float(np.corrcoef(x,y)[0,1]) if np.std(x)>1e-8 and np.std(y)>1e-8 else None
        summary.append(dict(row=i,sha256=source['sha256'],symbol=labels[i],rival=data.classes[rival],document_component=source['document_component'],style=source.get('style',''),baseline_rank=int(ranks[j]),cached_cosine=agreement,unmasked_margin=orig_margin,patches=len(boxes),trained_scale=scale,random_scale=random_scale if control else None,mask_agreement=correlation(maps['border_median'],maps['neutral_gray']),random_head_agreement=correlation(maps['border_median'],control['border_median']) if control else None,max_margin_drop=float(max(np.max(v) for v in maps.values()))))
        manifest.append(dict(row=i,source_record=source,width=image.width,height=image.height,patches=boxes))
        r.csv_out(args.output/'occlusion_patches.csv',details);r.csv_out(args.output/'occlusion_summary.csv',summary)
        print(f'{i}: {labels[i]}, rank {ranks[j]}, {len(boxes)*2} masks',flush=True)
    r.csv_out(args.output/'occlusion_patches.csv',details);r.csv_out(args.output/'occlusion_summary.csv',summary);r.csv_out(args.output/'image_failures.csv',failures)
    c.write_json(args.output/'configuration.json',dict(status='DEVELOPMENT_VALIDATION_ONLY',training_sha256=hashes,model_sha256=c.sha(checkpoint),implementation_sha256=c.sha(__file__),cache=data.info,seed=args.seed,support=args.support,selection_seed=args.selection_seed,selected=selected,completed=len(summary),selection_complete=len(summary)==len(selected),skip_unreproduced=skip_unreproduced,baseline_score_atol=.005,baseline_cache_cosine_min=.99,failures=failures,manifest=manifest,grid=args.grid,random_control=args.random_control,notes=['Original gallery only. Fixed true-versus-strongest-incorrect candidate margin under cached baseline.','Positive margin drop means the masked region supported the original margin; blue means removal increased the margin. Not causal pixel attribution.','Random control resets only downstream linear layers and rebuilds original prototypes; SigLIP2 is frozen. Heatmap scales differ for trained and random control.','Cases stratified by correctness and reference frequency; not a population performance estimate. Masks can be out of distribution.','Source files are unchanged. No test images.','Unreproduced cases are excluded only with explicit opt-in; no replacements and no relaxed tolerances. See baseline_verification.csv and image_failures.csv. Exclusions may bias the case study.']))
    page='<!doctype html><meta charset="utf-8"><title>PictoGlyph occlusion audit</title><style>body{font:15px system-ui;color:#263d43;background:#f2f1ed;margin:20px}section{background:white;padding:16px;margin-bottom:12px;border-radius:8px}.images{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0}img{max-width:240px;max-height:240px}figcaption{font-size:13px}</style><h1>PictoGlyph · Occlusion sensitivity</h1><p>Development validation only. Red: region supported the true-versus-rival margin. Blue: removal increased that margin. Random head control uses a separate scale.</p>'
    page+=f'<p>Completed {len(summary)} of {len(selected)} selected cases; {len(failures)} excluded. See <a href="baseline_verification.csv">baseline verification</a> and <a href="image_failures.csv">failures</a>.</p>'
    for row in summary:
        i=row['row'];page+=f'<section><h2>{html.escape(row["symbol"])} · row {i} · rank {row["baseline_rank"]}</h2><p>Fixed rival: {html.escape(row["rival"])} | trained scale ±{row["trained_scale"]:.4f}</p><div class="images">'
        for name in ['original','border_median','neutral_gray']+(['random_border_median','random_neutral_gray'] if args.random_control else []):page+=f'<figure><img src="row-{i}/{name}.png" alt="{name}"><figcaption>{name}</figcaption></figure>'
        page+='</div></section>'
    (args.output/'index.html').write_text(page,encoding='utf-8');print('Open',args.output/'index.html',flush=True)
    if not summary:raise ValueError('No source images could be explained; see image_failures.csv')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','training','image-root','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--device',default='auto');parser.add_argument('--seed',type=int,default=17);parser.add_argument('--support',type=int,default=10);parser.add_argument('--selection-seed',type=int,default=2026);parser.add_argument('--limit',type=int,default=24);parser.add_argument('--grid',type=int,default=6);parser.add_argument('--batch-size',type=int,default=16);parser.add_argument('--random-control',action='store_true');parser.add_argument('--skip-unreproduced',action='store_true',help='Exclude and record cases with unreproduced scores or rank; cache cosine failures remain fatal');args=parser.parse_args();args.dataset=None;run(c.load(args),args)


if __name__=='__main__':main()
