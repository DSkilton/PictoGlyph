"""Create local polygon overlays for selected Egyptian source images."""
import argparse
import html
import math
from collections import defaultdict
from pathlib import Path
from PIL import Image,ImageDraw
from pictoglyphml.experiments.inventory_common import new_output,finish,digest,write_csv
from pictoglyphml.experiments.research_source_common import completed_report,read_jsonl,local_file,recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def overlay(path,rows,out):
    """Draw source polygons on a reduced copy, retaining the source coordinate system."""
    with Image.open(path) as source:
        if source.width*source.height>100_000_000 or source.getexif().get(274,1)!=1: raise ValueError('Image needs safety or orientation review')
        source.load(); width,height=source.size; image=source.convert('RGB'); image.thumbnail((1800,1800))
    sx=image.width/width; sy=image.height/height; draw=ImageDraw.Draw(image); drawn=0
    for row in rows:
        for poly in row.get('polygon') or []:
            if not isinstance(poly,list) or len(poly)<6 or len(poly)%2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in poly): continue
            coords=list(zip(poly[::2],poly[1::2])); points=[(x*sx,y*sy) for x,y in coords]
            color='#00b878' if row['geometry_status']=='POLYGON_CHECKS_PASSED' else '#ff8c00'
            draw.line(points+[points[0]],fill=color,width=2);draw.text(points[0],row['annotation_id'],fill=color,stroke_width=1,stroke_fill='black');drawn+=1
    image.save(out);return drawn


def analyse(source,report,output,split=None,image_id=None,limit=12):
    """Verify source hashes and render local-only examples for manual inspection."""
    if not 1<=limit<=100: raise ValueError('Limit must be between 1 and 100')
    source=Path(source).resolve(strict=True);report=Path(report).resolve(strict=True)
    summary,paths,hashes=completed_report(report,['regions.jsonl','images.jsonl']);groups=defaultdict(list)
    for row in read_jsonl(paths['regions.jsonl']):
        if split and row['source_split']!=split: continue
        if image_id and row['source_image_id']!=image_id: continue
        groups[(row['source_split'],row['source_image_id'])].append(row)
    order=sorted(groups,key=lambda k:(not any(r['geometry_status']!='POLYGON_CHECKS_PASSED' or r.get('rights_review_required') for r in groups[k]),k))[:limit]
    if not order: raise ValueError('No matching source images in report')
    output=new_output(output,source,report); entries=[];sections=[]
    for i,key in enumerate(order):
        rows=groups[key]; row=rows[0]; name=row.get('image_path'); expected=row.get('image_sha256'); dest=f'overlay_{i:03d}.png'; error=None; count=0
        try:
            if not expected or summary['inputs'].get(name)!=expected: raise ValueError('No verified source image')
            path=local_file(source,name)
            if digest(path)!=expected: raise ValueError('Image changed after geometry audit')
            count=overlay(path,rows,output/dest)
            if digest(path)!=expected: raise ValueError('Image changed during review rendering')
        except (OSError,ValueError,KeyError,TypeError) as exc:
            error=str(exc);(output/dest).unlink(missing_ok=True)
        rights=any(r.get('rights_review_required') for r in rows)
        entries.append((*key,name,len(rows),count,rights,error));caption=html.escape(f'{key[0]} / {key[1]} — {name}; {len(rows)} regions; rights review={rights}')
        sections.append(f'<h2>{caption}</h2>'+ (f'<p>{html.escape(error)}</p>' if error else f'<img src="{dest}" style="max-width:100%" alt="Polygon overlay">'))
    (output/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Local review</title><h1>Local polygon review — not approval</h1><p>Green: geometry checks passed. Orange: held. Preserve source images locally.</p>'+''.join(sections),encoding='utf-8')
    write_csv(output/'review.csv',['split','image_id','source_file','regions','polygons_drawn','rights_review_required','error'],entries)
    f=FigureCollection(output);f.bars('review_counts','Manual review image selection',['Rendered','Not rendered'],{'Images':[sum(e[-1] is None for e in entries),sum(e[-1] is not None for e in entries)]});recheck(report,hashes)
    return finish(output,f,'Egyptian local review',['See review.html for local image overlays. This is not annotation or rights approval. Do not distribute source imagery without permission.'],dict(report=str(report),inputs=hashes,selected_images=len(entries),errors=sum(e[-1] is not None for e in entries),code_sha256=digest(__file__)))


def main():
    """Render selected images from a completed geometry audit."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--split');p.add_argument('--image-id');p.add_argument('--limit',type=int,default=12);a=p.parse_args();analyse(a.source,a.report,a.output,a.split,a.image_id,a.limit)


if __name__=='__main__': main()
