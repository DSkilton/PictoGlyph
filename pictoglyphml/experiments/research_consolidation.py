"""Consolidate existing PictoGlyph evidence without training or altering source experiments."""
from __future__ import annotations

import argparse
import html
import os
from pathlib import Path

from . import final_error_analysis as error
from . import dataset_integrity as integrity
from pictoglyphml.reporting import dissertation_figures as figures

# Exact, previously reported directories where available. Other runs are selected by status only if unique.
RUNS={
    'prototypes':('multiple-prototypes-','DEVELOPMENT_VALIDATION_ONLY','multiple-prototypes-20261209-164641'),
    'training':('augmentation-training-','DEVELOPMENT_VALIDATION_ONLY','augmentation-training-20261209-123456'),
    'relationship':('relationship-learning-','DEVELOPMENT_ONLY','relationship-learning-20261211-183242'),
    'final':('mmm-final-','FROZEN_RESERVED_MMM_EVALUATION',None),
    'segmentation':('segmentation-benchmark-','SOURCE_ANNOTATION_SEGMENTATION_PILOT','segmentation-benchmark-20261211-180251'),
    'screening':('met-screening-','DEVELOPMENT_SCREENING_ONLY','met-screening-20261210-153315'),
    'screen_review':('met-screening-evaluation-','DESCRIPTIVE_SCREENING_REVIEW_ONLY',None),
    'crop_review':('crop-evaluation-','DESCRIPTIVE_CROP_REVIEW_ONLY',None),
    'independent_screen':('met-screening-validation-','ARTEFACT_ID_DISJOINT_SCREENING_VALIDATION','met-screening-validation-20261211-165027'),
    'threshold_validation':('threshold-validation-','FROZEN_THRESHOLD_VALIDATION',None),
    'localisation':('met-localisation-','LOCALISATION_DEVELOPMENT_ONLY','met-localisation-20261211-165027'),
    'region_review':('region-evaluation-','DESCRIPTIVE_REGION_REVIEW_ONLY',None),
    'historical':('historical-audit-','DEVELOPMENT_EVIDENCE_AUDIT_ONLY','historical-audit-20261210-104206'),
    'analysis':('research-analysis-','DEVELOPMENT_VALIDATION_ONLY','research-analysis-20261209-215001'),
    'occlusion':('occlusion-analysis-','DEVELOPMENT_VALIDATION_ONLY','occlusion-analysis-20261210-100215'),
}


def status(path):
    for name in ('summary.json','configuration.json'):
        file=path/name
        if file.is_file():
            try:
                value=error.read_json(file)
                if isinstance(value,dict) and value.get('status'):return value['status']
            except (OSError,ValueError):pass
    return None


def select_runs(root, overrides):
    selected={};issues=[]
    for key,(prefix,expected,preferred) in RUNS.items():
        if key in overrides:
            p=Path(overrides[key]);p=p if p.is_absolute() else root/p
            if not p.is_dir() or status(p)!=expected:raise ValueError(f'{key}: invalid run or status: {p}')
            selected[key]=p.resolve();continue
        if preferred and (root/preferred).is_dir() and status(root/preferred)==expected:selected[key]=(root/preferred).resolve();continue
        matches=[p for p in sorted(root.glob(prefix+'*')) if p.is_dir() and status(p)==expected]
        if len(matches)==1:selected[key]=matches[0].resolve()
        else:issues.append(f'{key}: '+('not found' if not matches else 'ambiguous; select with --run '+key+'=PATH: '+', '.join(p.name for p in matches)))
    return selected,issues


def inventory(root,output):
    rows=[];files=[]
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.is_symlink():continue
        artifacts=[p for p in sorted(folder.iterdir()) if p.is_file() and not p.is_symlink() and p.suffix in ('.json','.csv','.jsonl')]
        if not artifacts:continue
        rows.append(dict(run=folder.name,status=status(folder) or 'NO_EXPLICIT_STATUS',metadata_files=len(artifacts),dashboard=(folder/'index.html').is_file()))
        for p in artifacts:files.append(dict(run=folder.name,file=p.name,bytes=p.stat().st_size,sha256=error.sha(p)))
    error.write_csv(output/'experiment_inventory.csv',rows,['run','status','metadata_files','dashboard']);error.write_csv(output/'evidence_fingerprints.csv',files,['run','file','bytes','sha256']);return len(rows),len(files)


def tex_escape(value):
    chars={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}','–':'--','−':'-'}
    return ''.join(chars.get(c,c) for c in str(value))


def latex_table(path,headers,rows,caption,label):
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{'+tex_escape(caption)+'}',r'\label{tab:'+label+'}',r'\begin{tabular}{l'+'r'*(len(headers)-1)+'}',r'\hline',' & '.join(map(tex_escape,headers))+r' \\',r'\hline']
    lines.extend(' & '.join(map(tex_escape,row))+r' \\' for row in rows);lines.extend([r'\hline',r'\end{tabular}',r'\end{table}']);path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def tables(selected,output):
    output.mkdir();count=0
    for key in ('final','relationship','segmentation'):
        if key not in selected:continue
        run=selected[key]
        if key=='final':
            d=error.read_json(run/'summary.json');rows=[[m.title(),*[f'{v[k]:.4f}' for k in error.METRICS]] for m,v in d['mean_across_seeds'].items()];headers=['Model','Top-1','Top-5','Top-10','MRR','Macro Top-1'];caption='Frozen MMM reserved retrieval, mean across seeds.'
        elif key=='relationship':
            d=error.read_csv(run/'summary.csv');rows=[[figures.LABELS.get(r['arm'],r['arm']),*[f'{float(r["retrieval."+k]):.4f}' for k in error.METRICS]] for r in d];headers=['Model','Top-1','Top-5','Top-10','MRR','Macro Top-1'];caption='Relationship-learning development validation, mean across seeds.'
        else:
            d=error.read_json(run/'summary.json');rows=[[f'{name.replace("_"," ")} ({partition}, IoU {threshold})',*[f'{v[k]:.4f}' for k in ('precision','recall','f1','mean_matched_iou')]] for partition in ('development','evaluation') for name,values in d[partition].items() for threshold,v in values.items()];headers=['Method','Precision','Recall','F1','Matched IoU'];caption='MEH source annotation segmentation; evaluation uses only the development-selected method.'
        latex_table(output/f'{key}.tex',headers,rows,caption,key);error.write_csv(output/f'{key}.csv',[dict(zip(headers,row)) for row in rows],headers);count+=1
    return count


def execute(experiments,cache,root,output,overrides=None,freeze=None,image_limit=1000,bootstrap=2000):
    experiments,cache,root=map(lambda p:Path(p).resolve(strict=True),(experiments,cache,root));output=Path(output).resolve()
    if output.is_relative_to(root) or output.is_relative_to(cache):raise ValueError('Output must be outside dataset and embedding cache')
    selected,issues=select_runs(experiments,overrides or {})
    if any(output.is_relative_to(p) for p in selected.values()):raise ValueError('Output cannot be inside source experiment')
    if 'final' not in selected:raise ValueError('Select the frozen MMM final run explicitly: '+ '; '.join(issues))
    final=selected['final'];freeze=Path(freeze).resolve(strict=True) if freeze else final.with_name(final.name+'-freeze.json')
    if not freeze.is_file():raise FileNotFoundError(f'Original freeze file missing: {freeze}; pass --freeze PATH')
    spec=error.read_json(freeze)
    if 'training' in selected:
        for name,digest in spec['training_files'].items():
            p=(selected['training']/name).resolve()
            if not p.is_relative_to(selected['training']) or error.sha(p)!=digest:raise ValueError(f'Frozen training input differs: {name}')
    if error.sha(freeze)!=error.read_json(final/'summary.json')['freeze_sha256']:raise ValueError('Original freeze checksum differs')
    output.mkdir(parents=True,exist_ok=False)
    count,nfiles=inventory(experiments,output);print(f'Inventoried {count} experiment directories, {nfiles} evidence files',flush=True)
    errors=output/'final_error_analysis';error_result=error.analyse(cache,final,freeze,errors,bootstrap);print('Reproduced reserved metrics from saved ranks',flush=True)
    audit=integrity.audit(cache,root,output/'integrity',image_limit);print('Completed split and image audit',flush=True)
    writer=figures.FigureWriter(output/'figures');figures.diagrams(writer)
    figures.final_figures(writer,final,errors)
    for key,fn in [('training',figures.augmentation_figures),('prototypes',figures.prototype_figures),('relationship',figures.relationship_figures),('segmentation',figures.segmentation_figures),('crop_review',figures.crop_figures),('analysis',figures.analysis_figures),('occlusion',figures.occlusion_figures),('historical',figures.historical_figures)]:
        if key in selected:writer.optional(key,lambda key=key,fn=fn:fn(writer,selected[key]))
    if 'analysis' in selected:writer.optional('risk coverage',lambda:figures.risk_figures(writer,selected['analysis']))
    if 'localisation' in selected:writer.optional('screening threshold',lambda:figures.threshold_figures(writer,selected['localisation'],selected.get('threshold_validation'),selected.get('independent_screen')))
    if 'screening' in selected:writer.optional('screening',lambda:figures.screening_figures(writer,selected['screening'],selected.get('screen_review')))
    if 'screening' in selected and 'screen_review' in selected:writer.optional('screening ROC',lambda:figures.screening_roc(writer,selected['screening'],selected['screen_review']))
    if 'relationship' in selected and 'training' in selected:writer.optional('PCA',lambda:figures.projection_figures(writer,selected['relationship'],selected['training']))
    writer.finish();ntables=tables(selected,output/'tables')
    links=[]
    for key,path in selected.items():
        dash=path/'index.html'
        if key=='relationship' and (path/'projections'/'index.html').is_file():dash=path/'projections'/'index.html'
        link=html.escape(os.path.relpath(dash,output),quote=True) if dash.is_file() else None
        links.append(f'<tr><td>{html.escape(key)}</td><td>{html.escape(path.name)}</td><td>{html.escape(status(path) or "Unknown")}</td><td>'+ (f'<a href="{link}">Original dashboard</a>' if link else 'No dashboard')+'</td></tr>')
    final_summary=error.read_json(final/'summary.json');summary={'status':'READ_ONLY_RESEARCH_CONSOLIDATION','training_performed':False,'selected_runs':{k:str(v) for k,v in selected.items()},'freeze_sha256':error.sha(freeze),'final_metrics':final_summary['mean_across_seeds'],'error_analysis':error_result,'integrity':audit,'inventory_runs':count,'inventory_files':nfiles,'figures':len(writer.items),'latex_tables':ntables,'unavailable_runs':issues,'skipped_figures':writer.skipped,'implementation_sha256':{p.name:error.sha(p) for p in map(Path,(__file__,error.__file__,integrity.__file__,figures.__file__))},'notes':['No training or rescoring; analyses are post hoc and do not change frozen selection.','Inventory hashes top-level JSON, JSONL and CSV, not every nested artefact; frozen selected checkpoints and prototypes are separately checked when training directory is available.','Figure manifest records the input paths and checksums of measured figures. Conceptual diagrams are not reverse-engineered database or deployment diagrams.','Missing/ambiguous sources are reported, not fabricated. Perceptual duplicate candidates are not confirmed leakage.']}
    error.write_json(output/'summary.json',summary)
    page='<!doctype html><meta charset="utf-8"><title>PictoGlyph research evidence</title><style>body{font:16px system-ui;background:#f4f3ef;color:#24373c;max-width:1200px;margin:auto;padding:24px}section{background:white;padding:20px;margin:15px 0;border-radius:6px}td,th{padding:8px;text-align:left;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}pre{white-space:pre-wrap}a{color:#28566a}</style><h1>PictoGlyph research consolidation</h1><section><h2>Assignment outputs</h2><p><a href="figures/index.html">Figure catalogue</a> · <a href="summary.json">Summary</a> · <a href="experiment_inventory.csv">Experiment inventory</a> · <a href="evidence_fingerprints.csv">Evidence fingerprints</a></p><p><a href="final_error_analysis/subgroups.csv">Final subgroup metrics</a> · <a href="final_error_analysis/confusions.csv">Confusions</a> · <a href="integrity/near_duplicate_candidates.csv">Near-duplicate candidates</a></p><p>LaTeX table fragments and CSV files are in tables/.</p></section><section><h2>Selected evidence</h2><table><tr><th>Role</th><th>Run</th><th>Scope</th><th>Link</th></tr>'+''.join(links)+'</table></section><section><h2>Missing or ambiguous evidence</h2><pre>'+html.escape('\n'.join(issues+writer.skipped) or 'None')+'</pre></section>'
    (output/'index.html').write_text(page,encoding='utf-8');return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--experiments',type=Path,required=True);parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--freeze',type=Path);parser.add_argument('--run',action='append',default=[],metavar='ROLE=PATH');parser.add_argument('--image-limit',type=int,default=1000,help='Random images per partition; 0 skips perceptual audit');parser.add_argument('--bootstrap',type=int,default=2000)
    args=parser.parse_args();overrides={}
    for value in args.run:
        key,sep,path=value.partition('=')
        if not sep or key not in RUNS or not path or key in overrides:parser.error(f'Invalid run override: {value}')
        overrides[key]=path
    result=execute(args.experiments,args.cache,args.root,args.output,overrides,args.freeze,args.image_limit,args.bootstrap)
    print(f"Consolidated {result['inventory_runs']} experiments; {result['figures']} figures, {result['latex_tables']} table sets. Open {args.output/'index.html'}",flush=True)
    for issue in result['unavailable_runs']+result['skipped_figures']:print('NOTE:',issue,flush=True)


if __name__=='__main__':main()
