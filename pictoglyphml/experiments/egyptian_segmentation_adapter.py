"""Audit Egyptian COCO polygon annotations without interpreting orientation as sign identity."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from pictoglyphml.experiments.inventory_common import new_output, finish, write_csv, digest
from pictoglyphml.experiments.research_source_common import acquisition_snapshot, recheck, source_id, write_jsonl
from pictoglyphml.experiments.visualisation_charts import FigureCollection

REPOSITORY = 'AhmedElTaher/Egyptian_Hieroglyphic_Signs_Segmentation_with_Orientation'
SPLITS = {'train':'train.json','validation':'Validation.json'}
STOCK_SOURCE = 'Ancient Egyptian Gods and Hieroglyphics Stock Image - Image of calligraphy, anubis_ 10666551_2.jpg'
STOCK_FILE = STOCK_SOURCE.replace('calligraphy, anubis', 'calligraphy anubis')
STOCK_SHA256 = 'a8e2c91ce78ccae95d066fd8ee5dda83409508fc40053cd8fce97728f4805e6b'


def unique_rows(rows):
    """Index COCO records by exact ID and reject ambiguous references."""
    result = {}
    for row in rows:
        key = source_id(row['id'])
        if key in result:
            raise ValueError(f'Duplicate COCO identifier: {key}')
        result[key] = row
    return result


def polygon_geometry(segmentation, width, height):
    """Validate polygon coordinates and calculate bounding geometry without rasterising."""
    if not isinstance(segmentation, list) or not segmentation:
        raise ValueError('Unsupported or absent polygon segmentation')
    xs = []; ys = []; area = 0.0
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon)<6 or len(polygon)%2:
            raise ValueError('Invalid polygon point count')
        if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in polygon):
            raise ValueError('Nonfinite or nonnumeric coordinate')
        x = polygon[::2]; y = polygon[1::2]
        if min(x)<0 or min(y)<0 or max(x)>width or max(y)>height:
            raise ValueError('Polygon extends beyond raster boundaries')
        a = abs(sum(x[i]*y[(i+1)%len(y)]-x[(i+1)%len(x)]*y[i] for i in range(len(x))))/2
        if a<=0:
            raise ValueError('Zero polygon area')
        area += a; xs.extend(x); ys.extend(y)
    return [min(xs),min(ys),max(xs),max(ys)],area


def image_info(path, row):
    """Check decoded raster size, format and orientation against the annotation."""
    with Image.open(path) as im:
        if im.width*im.height>100_000_000 or getattr(im,'n_frames',1)!=1:
            raise ValueError('Image exceeds safety limits or has multiple frames')
        if (im.width,im.height)!=(row['width'],row['height']):
            raise ValueError('COCO dimensions differ from raster')
        im.verify()
    with Image.open(path) as im:
        if im.getexif().get(274,1)!=1:
            raise ValueError('Nonstandard EXIF orientation requires review')
        im.load()


def stage(paths, hashes, repair_known_filename=False):
    """Audit source splits and stage every polygon record, retaining held candidates."""
    images = {}; documents = {}; groups = defaultdict(set); issues = []
    for split,name in SPLITS.items():
        data = json.loads(paths[name].read_text(encoding='utf-8'))
        docs = unique_rows(data['images']); categories = unique_rows(data['categories']); annotations = unique_rows(data['annotations'])
        documents[split]=(docs,categories,annotations)
        for iid,row in docs.items():
            original = row['file_name']; filename = original; problems=[]; sha = None
            if repair_known_filename and split == 'train' and iid == '2588' and original == STOCK_SOURCE and original not in paths and hashes.get(STOCK_FILE) == STOCK_SHA256:
                filename = STOCK_FILE
            try:
                path = paths[filename]; sha=hashes[filename]; image_info(path,row)
            except (KeyError,OSError,ValueError,Image.DecompressionBombError) as exc:
                problems.append(str(exc))
            if sha:
                groups[sha].add(split)
            images[(split,iid)] = dict(split=split,image_id=iid,filename=filename,source_filename=original,filename_mapping='EXPLICIT_COMMA_ALIAS' if filename!=original else None,rights_review_required=('stock image' in filename.lower()),image_sha256=sha,width=row.get('width'),height=row.get('height'),problems=problems)
    leaked = {h for h,s in groups.items() if len(s)>1}
    for image in images.values():
        if image['image_sha256'] in leaked:
            image['problems'].append('EXACT_IMAGE_HASH_CROSSES_SOURCE_SPLITS')
        for reason in image['problems']:
            issues.append((image['split'],image['image_id'],'image',reason))
    regions=[]
    for split,(_,categories,annotations) in documents.items():
        for aid,row in annotations.items():
            iid=source_id(row['image_id']); category=categories.get(source_id(row['category_id'])); image=images.get((split,iid)); reasons=[]; box=None; area=None
            if image is None:
                reasons.append('UNRESOLVED_IMAGE_REFERENCE')
            elif image['problems']:
                reasons.extend(image['problems'])
            if category is None:
                reasons.append('UNRESOLVED_CATEGORY_REFERENCE')
            if image is not None and not image['problems']:
                try:
                    box,area=polygon_geometry(row.get('segmentation'),image['width'],image['height'])
                except (ValueError,TypeError) as exc:
                    reasons.append(str(exc))
            for reason in reasons:
                issues.append((split,aid,'annotation',reason))
            regions.append(dict(source_split=split,annotation_id=aid,source_image_id=iid,image_path=image['filename'] if image else None,source_filename=image['source_filename'] if image else None,rights_review_required=image['rights_review_required'] if image else True,image_sha256=image['image_sha256'] if image else None,script='Egyptian hieroglyphic',sign_id=None,category_role='ORIENTATION_NOT_SIGN_IDENTITY',source_category=category,polygon=row.get('segmentation'),source_bbox_xywh=row.get('bbox'),polygon_bbox_xyxy=box,polygon_component_area_sum=area,coordinate_convention='COCO continuous raster coordinates',geometry_status='REVIEW_REQUIRED' if reasons else 'POLYGON_CHECKS_PASSED',review_reasons=reasons))
    return list(images.values()),regions,issues,leaked


def analyse(source, output, repair_known_filename=False):
    """Verify the acquired snapshot and generate a separate geometry report."""
    source=Path(source).resolve(strict=True)
    manifest, paths, hashes = acquisition_snapshot(source,repository=REPOSITORY)
    images,regions,issues,leaked=stage(paths,hashes,repair_known_filename)
    output=new_output(output,source)
    write_jsonl(output/'images.jsonl',images); write_jsonl(output/'regions.jsonl',regions)
    write_csv(output/'issues.csv',['split','source_id','record_type','reason'],issues)
    image_counts=Counter(i['split'] for i in images); status=Counter(r['geometry_status'] for r in regions)
    categories=Counter((r['source_category'] or {}).get('name','Unresolved') for r in regions)
    figures=FigureCollection(output)
    figures.bars('source_splits','Publisher image partitions',list(image_counts),{'Images':list(image_counts.values())})
    figures.bars('geometry_status','Polygon audit status',list(status),{'Regions':list(status.values())})
    figures.bars('orientation_classes','Publisher orientation categories',list(categories),{'Regions':list(categories.values())})
    recheck(source,hashes)
    return finish(output,figures,'Egyptian segmentation annotation staging',['Orientation classes are not sign identities. Source partitions retained, not approved.','Exact image hash leakage checked across source splits. Related artefacts and near-duplicate images require further review.','Polygon component area sum is not union mask area. Self-intersection, source bounding-box agreement and archaeological interpretation are not verified. No pixels are modified.'],{'schema_version':1,'source':str(source),'repository':manifest['repository'],'revision':manifest['revision'],'declared_licence':manifest.get('declared_licence'),'inputs':hashes,'images':len(images),'regions':len(regions),'geometry_status':dict(status),'cross_split_exact_hashes':len(leaked),'issues':len(issues),'filename_mappings':sum(i['filename_mapping'] is not None for i in images),'rights_review_regions':sum(r['rights_review_required'] for r in regions),'code_sha256':digest(__file__)})


def main():
    """Audit the pinned Egyptian acquisition directory."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repair-known-filename',action='store_true')
    args=parser.parse_args();analyse(args.source,args.output,args.repair_known_filename)


if __name__=='__main__':
    main()
