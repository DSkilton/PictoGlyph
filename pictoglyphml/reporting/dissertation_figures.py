"""Generate static, publication-ready figures from saved PictoGlyph results."""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from pictoglyphml.experiments.final_error_analysis import read_csv, read_json, sha, write_json

COLORS = ['#28566a','#b07532','#438474','#87649a','#bf6255','#82929a']
LABELS = {'existing_visual':'Existing visual','existing_fused':'Existing fused','matched_visual':'Matched visual','matched_fused':'Matched fused','contrastive_visual':'Contrastive visual','contrastive_fused':'Contrastive fused','relationship':'Relationship','shuffled_relationship':'Shuffled relationship','raw_siglip2':'Raw SigLIP2','relationship_style':'Relationship style space','shuffled_relationship_style':'Shuffled style space'}
METRIC_LABELS = {'top_1':'Top-1','top_5':'Top-5','top_10':'Top-10','mrr':'MRR','macro_top_1':'Macro Top-1'}
DIAGRAMS = {
    'research_pipeline': {'title':'PictoGlyph research workflow', 'nodes':[(.09,.72,'Source images\nand metadata'),(.35,.72,'Source checks\nand provenance'),(.61,.72,'Inscription\nscreening'),(.87,.72,'Candidate\nsign boxes'),(.87,.28,'Human correction\nand verification'),(.61,.28,'Sign crop and\nobservation evidence'),(.35,.28,'Frozen encoder and\nranked retrieval'),(.09,.28,'Review evidence\nand uncertainty')], 'edges':[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7)],'caption':'Logical research workflow; human verification is required. Individual components have been evaluated separately; this is not a measured end-to-end result.'},
    'fusion_architecture': {'title':'Visual and metadata fusion', 'nodes':[(.13,.78,'Sign image'),(.13,.26,'Recorded metadata\nand presence mask'),(.38,.78,'Frozen SigLIP2\nvisual features'),(.38,.26,'Metadata encoder'),(.64,.78,'Visual encoder'),(.64,.26,'Gated fusion\nwith visual fallback'),(.87,.51,'Normalised embedding\nand ranked prototypes')], 'edges':[(0,2),(1,3),(2,4),(3,5),(4,5),(4,6),(5,6)],'caption':'Conceptual architecture of visual-only and gated multimodal retrieval; the visual path remains available when metadata is absent. Not an exact layer-by-layer computational graph.'},
    'relationship_architecture': {'title':'Relationship-aware representation learning', 'nodes':[(.12,.66,'Cached visual\nfeatures'),(.36,.66,'Shared visual\nencoder'),(.36,.21,'Recorded style\nmetadata'),(.64,.75,'Identity embedding\nand fusion'),(.64,.28,'Visual-only\nstyle head'),(.88,.75,'Identity and\ncontrastive loss'),(.88,.28,'Style prediction\nloss')], 'edges':[(0,1),(1,3),(2,3),(1,4),(3,5),(4,6),(2,6)],'caption':'Conceptual development model. The relationship head receives visual features, not style as input; recorded style supervises the relationship objective. Contrastive positives use distinct source-document components.'},
    'observation_evidence': {'title':'Observation-level evidence relationships', 'nodes':[(.14,.73,'Source artefact\n/ image'),(.38,.73,'Inscription\nevidence'),(.63,.73,'Observation /\nsign occurrence'),(.87,.73,'Symbol identity\n(assertion)'),(.63,.25,'Crop, coordinates\nand source hash'),(.38,.25,'Context assertions\nand provenance'),(.87,.25,'Review status\nand uncertainty')], 'edges':[(0,1),(1,2),(2,3),(2,4),(2,5),(2,6)],'caption':'Logical evidence model inspired by the observation export schema; not a verified physical PostgreSQL ERD or UML class diagram. Assertions may be source-recorded, uncertain or reviewed.'}
}


def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.alpha':.22,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})


class FigureWriter:
    def __init__(self, output):
        configure();self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False);self.items=[];self.skipped=[]

    def save(self, fig, name, title, caption, sources=(), kind='measured'):
        try:
            fig.savefig(self.output/f'{name}.pdf',bbox_inches='tight',pad_inches=.12)
            fig.savefig(self.output/f'{name}.png',dpi=300,bbox_inches='tight',pad_inches=.12)
            fig.savefig(self.output/f'{name}.svg',bbox_inches='tight',pad_inches=.12)
            self.items.append({'id':name,'title':title,'caption':caption,'kind':kind,'sources':[{'path':str(p),'sha256':sha(p)} for p in sources]})
        finally:plt.close(fig)

    def finish(self):
        write_json(self.output/'figure_manifest.json',{'figures':self.items,'skipped':self.skipped,'implementation_sha256':sha(__file__)})
        cards=[]
        for item in self.items:
            n=item['id'];cards.append(f'<article><h2>{html.escape(item["title"])}</h2><p>{html.escape(item["kind"])}</p><img src="{n}.png" loading="lazy" alt="{html.escape(item["title"],quote=True)}"><p>{html.escape(item["caption"])}</p><p><a href="{n}.pdf">PDF</a> · <a href="{n}.svg">SVG</a> · <a href="{n}.png">PNG</a></p></article>')
        (self.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PictoGlyph figures</title><style>body{font:16px system-ui;max-width:1100px;margin:auto;background:#f4f3ef;color:#24373c;padding:20px}article{background:white;padding:20px;margin:16px 0}img{max-width:100%;height:auto}a{color:#28566a}</style><h1>Dissertation figure catalogue</h1><p>Measured results and conceptual diagrams are labelled separately.</p>'+''.join(cards)+'<h2>Unavailable outputs</h2><pre>'+html.escape('\n'.join(self.skipped))+'</pre>',encoding='utf-8')

    def optional(self,name,fn):
        try:fn()
        except (FileNotFoundError,KeyError,ValueError,IndexError,TypeError,OSError) as exc:self.skipped.append(f'{name}: {type(exc).__name__}: {exc}');plt.close('all')


def grouped(ax, labels, series, ylabel='Score', unit=True):
    x=np.arange(len(labels));width=.8/len(series)
    for i,(name,values) in enumerate(series):ax.bar(x+(i-(len(series)-1)/2)*width,values,width*.94,label=name,color=COLORS[i%len(COLORS)],edgecolor='white',linewidth=.5)
    ax.set_xticks(x,labels);ax.set_ylabel(ylabel);ax.grid(axis='y');ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.01,1),fontsize=9);
    if unit:ax.set_ylim(0,1.08)


def horizontal(ax, names, values, xlabel, color=None, limits=None):
    y=np.arange(len(names));ax.barh(y,values,color=color or COLORS[0],height=.62);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel(xlabel);ax.grid(axis='x');ax.axvline(0,color='#333333',lw=.6)
    if limits:ax.set_xlim(*limits)
    for j,v in enumerate(values):
        ax.annotate(f'{v:.3f}',(v,j),xytext=(4 if v>=0 else -4,0),textcoords='offset points',va='center',ha='left' if v>=0 else 'right',fontsize=8)


def diagrams(writer):
    for name,spec in DIAGRAMS.items():
        fig,ax=plt.subplots(figsize=(10,4.2));ax.set_xlim(-.04,1.04);ax.set_ylim(0,1);ax.axis('off');w,h=.19,.21
        for x,y,text in spec['nodes']:
            ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.012,rounding_size=.022',facecolor='#edf2f3',edgecolor=COLORS[0],lw=1.2,zorder=2));ax.text(x,y,text,ha='center',va='center',fontsize=9,zorder=3)
        for a,b in spec['edges']:
            if name=='relationship_architecture' and (a,b)==(2,6):
                ax.plot([.36,.36,.88],[.095,.055,.055],color='#53666a',lw=1.15,zorder=1);ax.add_patch(FancyArrowPatch((.88,.055),(.88,.16),arrowstyle='-|>',mutation_scale=13,lw=1.15,color='#53666a',zorder=1));continue
            x,y,_=spec['nodes'][a];u,v,_=spec['nodes'][b];dx,dy=u-x,v-y;scale=1/max(abs(dx)/(w/2+.014),abs(dy)/(h/2+.014));ax.add_patch(FancyArrowPatch((x+dx*scale,y+dy*scale),(u-dx*scale,v-dy*scale),arrowstyle='-|>',mutation_scale=13,lw=1.15,color='#53666a',zorder=1))
        ax.set_title(spec['title'],pad=8);writer.save(fig,name,spec['title'],spec['caption'],kind='conceptual')


def final_figures(writer, final, errors):
    source=final/'summary.json';data=read_json(source);values=data['mean_across_seeds'];fig,ax=plt.subplots(figsize=(8,4));grouped(ax,list(METRIC_LABELS.values()),[(m.title(),[values[m][k] for k in METRIC_LABELS]) for m in ('visual','fused')]);ax.set_title('Frozen MMM reserved retrieval');writer.save(fig,'reserved_retrieval','Frozen MMM reserved retrieval',f"Mean across the fixed seeds; {data['reserved_queries']} shared queries. Source-document disjoint, not independently verified artefact-disjoint. No tuning on this partition.",[source])
    source=errors/'subgroups.csv';rows=read_csv(source)
    for dimension,heading in [('style','Source writing style'),('frequency','Reference class frequency'),('document_component','Source-document component')]:
        subset=[r for r in rows if r['dimension']==dimension]
        if not subset:continue
        if dimension=='frequency':subset.sort(key=lambda r:['0','1–4','5–19','20–99','100+'].index(r['value']))
        fig,ax=plt.subplots(figsize=(max(7,len(subset)*.8),4));names=[f'{r["value"]}\n(n={r["queries"]})' for r in subset];
        if dimension=='document_component':names=[f'Component {i+1}\n(n={r["queries"]})' for i,r in enumerate(subset)]
        grouped(ax,names,[(m.title(),[float(r[f'{m}_top_1']) for r in subset]) for m in ('visual','fused')]);ax.set_title(f'Reserved retrieval by {heading.lower()}');writer.save(fig,f'reserved_{dimension}',heading+' performance','Descriptive subgroup Top-1, averaged across seeds on shared queries. Counts are unique queries, not seed-query repetitions. Component numbering follows sorted source IDs in the accompanying CSV.',[source])
    source=errors/'paired_component_bootstrap.csv';rows=read_csv(source)
    if rows:
        fig,ax=plt.subplots(figsize=(7,2.5));y=np.arange(len(rows));mid=np.array([float(r['delta']) for r in rows]);lo=np.array([float(r['lower']) for r in rows]);hi=np.array([float(r['upper']) for r in rows]);ax.hlines(y,lo,hi,color=COLORS[0],lw=2);ax.scatter(mid,y,color=COLORS[0]);ax.axvline(0,color='#333333',ls='--');ax.set_yticks(y,[METRIC_LABELS[r['metric']] for r in rows]);ax.set_xlabel('Fused minus visual (score difference)');ax.set_title('Paired component bootstrap');writer.save(fig,'reserved_paired_delta','Paired reserved retrieval differences',f"Percentile intervals from resampling {rows[0]['components']} source components after averaging seeds per query. Exploratory, conditional on fixed models; not independent replications.",[source])
    source=errors/'partition_distribution.csv';rows=read_csv(source);fig,ax=plt.subplots(figsize=(7,4));counts=sorted([int(r['count']) for r in rows if r['partition']=='reference' and r['dimension']=='symbol'],reverse=True);ax.plot(np.arange(1,len(counts)+1),counts,color=COLORS[0]);ax.set_yscale('log');ax.set_xlabel('Reference class rank by frequency');ax.set_ylabel('Occurrences (log scale)');ax.grid();ax.set_title('MMM reference class imbalance');writer.save(fig,'reference_class_imbalance','Reference class imbalance','All eligible reference classes; sorted counts, not semantic similarity.',[source])
    source=errors/'metadata_presence.csv';rows=read_csv(source);fields=list(dict.fromkeys(r['field'] for r in rows));fig,ax=plt.subplots(figsize=(9,4.5));grouped(ax,[f.replace('_','\n') for f in fields],[(part.title(),[int(next(r['recorded'] for r in rows if r['partition']==part and r['field']==f))/max(1,int(next(r['records'] for r in rows if r['partition']==part and r['field']==f))) for f in fields]) for part in ('reference','validation','test')],ylabel='Recorded fraction');ax.set_title('MMM metadata availability');writer.save(fig,'mmm_metadata_coverage','MMM metadata availability','Nonmissing source fields; zero includes absent columns. This is not verified historical metadata.',[source])


def relationship_figures(writer, run):
    source=run/'summary.csv';rows=read_csv(source);names=[LABELS.get(r['arm'],r['arm']) for r in rows];fig,ax=plt.subplots(figsize=(8,4.6));grouped(ax,names,[(METRIC_LABELS[k],[float(r[f'retrieval.{k}']) for r in rows]) for k in ('top_1','mrr','macro_top_1')]);ax.tick_params(axis='x',rotation=30);plt.setp(ax.get_xticklabels(),ha='right');ax.set_title('Relationship learning: validation retrieval');writer.save(fig,'relationship_retrieval','Relationship-learning retrieval','Development validation only, same queries across seeds. Not a replacement for the earlier frozen reserved evaluation.',[source])
    fig,ax=plt.subplots(figsize=(8,4.6));grouped(ax,names,[('Same identity',[float(r['identity_geometry.same_distance']) for r in rows]),('Different identity',[float(r['identity_geometry.different_distance']) for r in rows])],ylabel='Mean cosine distance',unit=False);ax.tick_params(axis='x',rotation=30);plt.setp(ax.get_xticklabels(),ha='right');ax.set_title('Identity embedding geometry');writer.save(fig,'relationship_distances','Identity embedding distances','Measured in the original embedding space; distances are not projection distances. Contrastive supervision uses cross-document positives.',[source])
    selected=[r for r in rows if r.get('relationship_prediction.accuracy')];fig,ax=plt.subplots(figsize=(7,4));grouped(ax,[LABELS[r['arm']] for r in selected],[('Style accuracy',[float(r['relationship_prediction.accuracy']) for r in selected]),('Macro style accuracy',[float(r['relationship_prediction.macro_accuracy']) for r in selected]),('Style neighbour purity',[float(r['relationship_geometry.neighbour_purity_at_5']) for r in selected])]);ax.set_title('Visual-only relationship head');writer.save(fig,'relationship_style_prediction','Style relationship prediction','Recorded and shuffled relationship targets; the style head is not given style input. Style may be confounded with source-document characteristics.',[source])
    selected=[r for r in rows if r.get('metadata_intervention.recorded_minus_wrong_mrr')];fig,ax=plt.subplots(figsize=(8,4));grouped(ax,[LABELS[r['arm']] for r in selected],[('Recorded minus wrong',[float(r['metadata_intervention.recorded_minus_wrong_mrr']) for r in selected]),('Recorded minus absent',[float(r['metadata_intervention.recorded_minus_absent_mrr']) for r in selected])],ylabel='MRR difference',unit=False);ax.tick_params(axis='x',rotation=20);plt.setp(ax.get_xticklabels(),ha='right');ax.axhline(0,color='#333333',lw=.6);ax.set_title('Metadata counterfactuals');writer.save(fig,'relationship_counterfactuals','Recorded, wrong and absent metadata','Within-model query metadata interventions, holding image and gallery fixed. Development validation only.',[source])
    source=run/'projections'/'silhouette.json';records=read_json(source)
    for field in ('identity','style'):
        subset=[r for r in records if r['label']==field and r['silhouette_cosine'] is not None];fig,ax=plt.subplots(figsize=(7,4.8));horizontal(ax,[LABELS.get(r['space'],r['space']) for r in subset],[r['silhouette_cosine'] for r in subset],'Cosine silhouette',limits=(-1,1.12));ax.set_title(f'{field.title()} silhouette in original space');writer.save(fig,f'{field}_silhouette',f'{field.title()} silhouette','Saved single-seed validation sample; singleton classes excluded from silhouette. The plotted values are high-dimensional cosine silhouettes, not scores calculated on 2D projections.',[source])


def segmentation_figures(writer,run):
    source=run/'summary.json';data=read_json(source);names=list(data['development']);fig,ax=plt.subplots(figsize=(8,3.3));horizontal(ax,[n.replace('_',' ').title() for n in names],[data['development'][n]['0.5']['f1'] for n in names],'F1 at IoU 0.50',limits=(0,1.08));ax.set_title('MEH development segmentation');writer.save(fig,'segmentation_selection','MEH method comparison',f"{data['development_pages']} development pages. Winner selected by development F1. Source-provided annotations are not expert verified.",[source])
    winner=data['winner'];result=data['evaluation'][winner];fig,ax=plt.subplots(figsize=(7,4));grouped(ax,['IoU 0.50','IoU 0.75'],[(('Mean matched IoU' if k=='mean_matched_iou' else k.title()),[result[t][k] for t in ('0.5','0.75')]) for k in ('precision','recall','f1','mean_matched_iou')]);ax.set_title('MEH selected method on separate pages');writer.save(fig,'segmentation_evaluation','MEH selected-method evaluation',f"{data['evaluation_pages']} evaluation pages. Mean matched IoU is conditional on successful matches. Not an evaluation of museum images.",[source])


def screening_figures(writer,run,review):
    source=run/'summary.json';data=read_json(source);pairs=sorted(data['department_images'].items(),key=lambda p:p[1],reverse=True);fig,ax=plt.subplots(figsize=(8,5.4));ax.barh(np.arange(len(pairs)),[v for _,v in pairs],color=COLORS[0]);ax.set_yticks(np.arange(len(pairs)),[k for k,_ in pairs],fontsize=8);ax.invert_yaxis();ax.set_xlabel('Local images');ax.set_title('MET catalogue associations by department');ax.grid(axis='x');writer.save(fig,'museum_collection','MET collection distribution','Candidate catalogue joins; count of photographs, not independent artefacts or verified inscriptions.',[source])
    if review:
        source=review/'summary.json';review_data=read_json(source)
        if review_data['queue_sha256']!=data['queue_sha256'] or sha(run/'screening_review.csv')!=review_data['review_sha256']:raise ValueError('Screening review does not match selected batch')
        data=review_data;keys=list(data['decisions']);fig,ax=plt.subplots(figsize=(6.8,3));ax.barh(np.arange(len(keys)),[data['decisions'][k] for k in keys],color=COLORS[:len(keys)]);ax.set_yticks(np.arange(len(keys)),[k.replace('_',' ').title() for k in keys]);ax.invert_yaxis();ax.set_xlabel('Reviewed images');ax.set_title(f"Museum screening pilot (AUC {data['roc_auc_on_definite_reviews']:.4f})");writer.save(fig,'museum_screening_review','Museum screening review','Development stratified sample; AUC excludes uncertain cases and measures ranking, not classification accuracy or population prevalence.',[source])


def crop_figures(writer,run):
    source=run/'summary.json';data=read_json(source);pairs=sorted(data['decisions'].items(),key=lambda p:p[1],reverse=True);fig,ax=plt.subplots(figsize=(7,3.2));ax.barh(np.arange(len(pairs)),[v for _,v in pairs],color=COLORS[0]);ax.set_yticks(np.arange(len(pairs)),[k.replace('_',' ').title() for k,_ in pairs]);ax.invert_yaxis();ax.set_xlabel('Reviewed crop proposals');ax.set_title('Museum sliding-window crop review');writer.save(fig,'museum_crop_quality','Museum crop review','Human review of proposed crops, not sign segmentation recall. Proposals may overlap; counts are not independent artefacts.',[source])


def augmentation_figures(writer,run):
    source=run/'summary.csv';rows=[r for r in read_csv(source) if r['support']=='10' and r['cohort']=='all_classes' and r['method'].endswith('_pooled_gallery')];
    if not rows:raise ValueError('No pooled support-10 all-class metrics')
    fig,ax=plt.subplots(figsize=(8,4));horizontal(ax,[r['method'].replace('_pooled_gallery','').replace('_',' ') for r in rows],[float(r['mrr']) for r in rows],'Validation MRR',limits=(0,1.08));ax.set_title('Augmentation training comparison');writer.save(fig,'augmentation_comparison','Augmentation training comparison','Fixed support limit 10, pooled reference gallery; original validation queries. No reserved-partition comparison.',[source])


def analysis_figures(writer,run):
    source=run/'shap_distributions.csv';rows=[r for r in read_csv(source) if r['gallery']=='pooled_gallery' and r['bucket']=='all'];fig,ax=plt.subplots(figsize=(7,3));
    for i,r in enumerate(rows):
        lo,q1,mid,q3,hi=[float(r[k]) for k in ('q05','q25','median','q75','q95')];ax.hlines(i,lo,hi,color=COLORS[i%len(COLORS)],lw=1.8);ax.hlines(i,q1,q3,color=COLORS[i%len(COLORS)],lw=9);ax.scatter(mid,i,color='white',edgecolor='#222222',zorder=3)
    ax.set_yticks(np.arange(len(rows)),[r['feature'].replace('_',' ').title() for r in rows]);ax.axvline(0,color='#555555',ls='--');ax.set_xlabel('Contribution to true-versus-rival margin');ax.set_title('Modality contribution distributions');writer.save(fig,'shap_distributions','Modality contributions','Median, interquartile interval and 5th–95th percentiles. Image and metadata are finite-background interventional Shapley values; interaction is a separate contrast. Shared validation queries, not causal attribution.',[source])
    source=run/'paired_bootstrap.csv';rows=[r for r in read_csv(source) if r['gallery']=='pooled_gallery' and r['metric']=='mrr' and r['bucket']=='all' and r.get('ci_low') not in ('',None)];
    if rows:
        fig,ax=plt.subplots(figsize=(8,4));y=np.arange(len(rows));lo=[float(r['ci_low']) for r in rows];hi=[float(r['ci_high']) for r in rows];mid=[float(r['delta']) for r in rows];ax.hlines(y,lo,hi,color=COLORS[0],lw=2);ax.scatter(mid,y,color=COLORS[0]);ax.set_yticks(y,[r['comparison'].replace('_',' ') for r in rows]);ax.axvline(0,color='#333333',ls='--');ax.set_xlabel('Full model minus comparison MRR');ax.set_title('Validation modality interventions');writer.save(fig,'validation_ablation','Validation intervention differences','Paired document-component bootstrap percentile intervals; exploratory, conditional on fixed models and small number of validation components.',[source])


def projection_figures(writer,run,training):
    from sklearn.decomposition import PCA
    source=run/'projections'/'sample.json';sample=read_json(source);ids=np.array(sample['rows'],dtype=int);index_file=run/'occurrence_index.jsonl';idx=[json.loads(line) for line in index_file.read_text().splitlines()];lookup={r['row']:r['source_record'] for r in idx}
    if len(lookup)!=len(idx) or len(set(ids.tolist()))!=len(ids) or [lookup[i]['sha256'] for i in ids]!=sample['sha256'] or any(lookup[i]['partition']!='validation' for i in ids):raise ValueError('Projection sample identity mismatch')
    config=read_json(run/'configuration.json');seed=int(config['arguments']['seeds'][0]);styles=np.array([lookup[i].get('style') or 'Unknown' for i in ids]);labels=np.array([lookup[i]['symbol_code'] for i in ids]);sources=[source,index_file,run/'configuration.json'];spaces={}
    for name,path,key in [('Existing fused',training/f'seed-{seed}'/'fused_consistency'/'pooled_gallery'/'occurrence_embeddings.npz','combined'),('Relationship identity',run/f'seed-{seed}'/'relationship'/'embeddings.npz','combined'),('Relationship style',run/f'seed-{seed}'/'relationship'/'embeddings.npz','style'),('Shuffled style',run/f'seed-{seed}'/'shuffled_relationship'/'embeddings.npz','style')]:
        with np.load(path,allow_pickle=False) as a:
            if not np.array_equal(a['rows'],np.arange(len(idx))):raise ValueError('Embedding row order mismatch')
            matrix=a[key][ids];points=PCA(n_components=2).fit_transform(matrix);spaces[name]=points;sources.append(path)
    for names,lab,kind in [(['Existing fused','Relationship identity'],labels,'identity'),(['Relationship style','Shuffled style'],styles,'style')]:
        frequent=[k for k,_ in Counter(lab).most_common(8)];fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained');palette=plt.get_cmap('tab10')
        for ax,name in zip(axes,names):
            points=spaces[name];other=~np.isin(lab,frequent);ax.scatter(*points[other].T,s=9,color='#cccccc',alpha=.4,label='Other',rasterized=True)
            for j,k in enumerate(frequent):mask=lab==k;ax.scatter(*points[mask].T,s=13,color=palette(j),alpha=.75,label=k,rasterized=True)
            ax.set_title(name);ax.set_xlabel('PC1');ax.set_ylabel('PC2');ax.grid();
        handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=5,frameon=False,fontsize=8);writer.save(fig,f'pca_{kind}',f'PCA comparison — {kind}','Same saved validation observations, independently fitted PCA axes per space. Colours consistent within figure; only eight most frequent categories highlighted. No cluster-quality inference from the projection alone.',list(dict.fromkeys(sources)))


def screening_roc(writer,run,review):
    source=review/'reviewed_screening.csv';summary=read_json(review/'summary.json');q=run/'queue.json';rfile=run/'screening_review.csv';expected=read_json(run/'summary.json')
    if summary['queue_sha256']!=expected['queue_sha256'] or sha(q)!=summary['queue_sha256'] or sha(rfile)!=summary['review_sha256']:raise ValueError('Screening review identity mismatch')
    lookup={r['candidate_id']:r for r in read_json(q)};records=read_csv(source);seen=set();scores=[];targets=[]
    for r in records:
        c=lookup[r['candidate_id']]
        if r['candidate_id'] in seen or r['image_sha256']!=c['image_sha256'] or r['object_id']!=c['object_id'] or not np.isclose(float(r['screening_margin']),c['screening_margin'],rtol=0,atol=1e-12):raise ValueError('Review evidence mismatch')
        seen.add(r['candidate_id'])
        if r['decision'] in ('WRITING_VISIBLE','NO_WRITING_VISIBLE'):scores.append(c['screening_margin']);targets.append(int(r['decision']=='WRITING_VISIBLE'))
    from sklearn.metrics import roc_curve,roc_auc_score
    auc=roc_auc_score(targets,scores)
    if not np.isclose(auc,summary['roc_auc_on_definite_reviews'],rtol=0,atol=1e-10):raise ValueError('Saved AUC mismatch')
    x,y,_=roc_curve(targets,scores,drop_intermediate=False);fig,ax=plt.subplots(figsize=(5,4.6));ax.step(x,y,where='post',color=COLORS[0],label=f'Observed AUC = {auc:.4f}');ax.plot([0,1],[0,1],ls='--',color='#999999',label='Random ranking');ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title='Development screening ROC');ax.grid();ax.legend(frameon=False,loc='lower right');writer.save(fig,'screening_roc','Museum screening ROC',f"{sum(targets)} positive and {len(targets)-sum(targets)} negative definite reviews; uncertain excluded. Stratified development data, not independent threshold validation.",[source,q,rfile,review/'summary.json'])


def occlusion_figures(writer,run):
    source=run/'occlusion_summary.csv';rows=sorted(read_csv(source),key=lambda r:int(r['row']));config=read_json(run/'configuration.json')
    if not rows:raise ValueError('No completed occlusion cases')
    selected=rows[:min(3,len(rows))];fig,axes=plt.subplots(len(selected),3,figsize=(8,len(selected)*2.7),squeeze=False);sources=[source,run/'configuration.json']
    for i,r in enumerate(selected):
        folder=run/f'row-{r["row"]}'
        for j,(filename,title) in enumerate([('original.png','Original crop'),('border_median.png','Border median mask'),('neutral_gray.png','Neutral grey mask')]):
            path=folder/filename;axes[i,j].imshow(plt.imread(path));axes[i,j].axis('off');axes[i,j].set_title(title if i==0 else '',fontsize=9);sources.append(path)
        axes[i,0].text(0,-.08,f'{r["symbol"]} · rank {r["baseline_rank"]}',transform=axes[i,0].transAxes,fontsize=8)
        axes[i,2].text(0,-.08,f'Per-case scale ±{float(r["trained_scale"]):.4f}',transform=axes[i,2].transAxes,fontsize=8)
    fig.suptitle('Occlusion sensitivity examples');fig.tight_layout(rect=(0,0,1,.96));writer.save(fig,'occlusion_examples','Occlusion sensitivity case studies',f"First {len(selected)} successfully completed cases in ascending row order, not selected by visual effect. Red: positive margin drop; blue: removal improves true-versus-rival margin. Per-image scales; not causal attribution. {config['completed']} completed of {len(config['selected'])} selected; exclusions may bias results.",sources)


def historical_figures(writer,run):
    source=run/'metadata_coverage.csv';rows=read_csv(source);fields=['style','material','region','period','date_from','date_to','culture','religion','trade_routes'];exports=sorted({r['export'] for r in rows if r['scope']=='sign_with_reviewed_parent' and r['partition']=='all_development'})
    if not exports:raise ValueError('No observation export in historical audit')
    if len(exports)!=1:raise ValueError('Multiple observation exports: use coverage CSV directly; do not sum revisions')
    subset=[r for r in rows if r['export']==exports[0] and r['scope']=='sign_with_reviewed_parent' and r['partition']=='all_development' and r['field'] in fields]
    if len({r['dataset'] for r in subset})!=1:raise ValueError('Multiple datasets: do not combine coverage cohorts')
    fig,ax=plt.subplots(figsize=(8,4));grouped(ax,[r['field'].replace('_','\n') for r in subset],[(name,[int(r[key])/max(1,int(r['records'])) for r in subset]) for name,key in [('Verified','verified'),('Source recorded','source_recorded')]],ylabel='Fraction of sign records');ax.set_title('Historical assertion availability');writer.save(fig,'historical_coverage','Historical metadata coverage','One observation export, reviewed-parent inheritance only; source-recorded assertions are not verified. Missing or uncertain values are not converted into positive evidence.',[source])


def prototype_figures(writer,run):
    source=run/'summary.csv';prefix='fused_pooled_gallery_';rows=[r for r in read_csv(source) if r['support']=='10' and r['cohort']=='all_classes' and r['method'].startswith(prefix)]
    if not rows:raise ValueError('No selected prototype comparison')
    names=[r['method'][len(prefix):].replace('_',' ') for r in rows];fig,ax=plt.subplots(figsize=(7,3.7));horizontal(ax,names,[float(r['mrr']) for r in rows],'Validation MRR',limits=(0,1.08));ax.set_title('Single versus multiple prototypes');writer.save(fig,'prototype_comparison','Prototype strategy comparison','Fused model, pooled reference gallery, support 10. Multiple-prototype strategies share a per-class prototype budget; the single prototype has a different budget. Development only.',[source])


def threshold_figures(writer,localisation,validation=None,independent=None):
    source=localisation/'screening_threshold.json';development=read_json(source);loc=read_json(localisation/'summary.json')
    if sha(source)!=loc['threshold_sha256']:raise ValueError('Frozen threshold fingerprint differs')
    groups=[('Development',development,source)]
    if validation and independent:
        path=validation/'summary.json';data=read_json(path);batch=read_json(independent/'summary.json')
        if data['frozen_threshold_sha256']!=sha(source) or batch['frozen_threshold_sha256']!=sha(source) or sha(independent/'screening_review.csv')!=data['review_sha256']:raise ValueError('Independent threshold evidence differs')
        groups.append(('Independent review',data,path))
    for label_,data,path in groups:
        keys=['recall','specificity','precision','accuracy'];fig,ax=plt.subplots(figsize=(7,4));grouped(ax,[k.title() for k in keys],[(name,[np.nan if data[key][k] is None else float(data[key][k]) for k in keys]) for name,key in [('SigLIP2','siglip'),('Catalogue hint','catalogue_hint')]]);ax.set_title(f'{label_}: writing screening');writer.save(fig,'screening_threshold_'+('validation' if path!=source else 'development'),label_+' screening threshold metrics','The threshold was selected on the development batch for recall. Independent review, when available, uses the unchanged threshold. Stratified sample; missing metrics are undefined, not zero.',list(dict.fromkeys([path,source])))


def risk_figures(writer,run):
    source=run/'risk_coverage.csv';rows=[r for r in read_csv(source) if r['gallery']=='pooled_gallery' and r['arm']=='fused' and r['signal'] in ('top_two_margin','top_score')];fig,ax=plt.subplots(figsize=(7,4));
    if not rows:raise ValueError('No pooled fused risk curves')
    for i,signal in enumerate(('top_two_margin','top_score')):
        for j,seed in enumerate(sorted({r['seed'] for r in rows})):
            selected=sorted((r for r in rows if r['signal']==signal and r['seed']==seed),key=lambda r:float(r['coverage']));ax.plot([float(r['coverage']) for r in selected],[float(r['risk']) for r in selected],color=COLORS[i],ls=('-', '--', ':')[j%3],lw=1.2,label=f'{signal.replace("_"," ")} · seed {seed}')
    ax.set(xlabel='Accepted query fraction',ylabel='Error fraction among accepted queries',title='Validation risk–coverage curves',xlim=(0,1.02),ylim=(0,1.02));ax.grid();ax.legend(frameon=False,fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1));writer.save(fig,'risk_coverage','Risk–coverage curves','Descriptive validation curves; scores are uncalibrated, and no deployment threshold is selected. Seeds share validation queries.',[source])
