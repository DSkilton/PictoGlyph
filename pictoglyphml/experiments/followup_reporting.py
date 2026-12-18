"""Project recorded embeddings, version aggregate evidence and prepare a private notebook copy."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from pictoglyphml.experiments.lire_followup import read_json,write_json
from pictoglyphml.knowledge_graph.versioning import add_node,add_edge,verify_database,counts,digest


def checked_summary(folder):
    report=read_json(folder/'summary.json')
    for name,expected in report['output_sha256'].items():
        path=folder/name
        if path.parent!=folder or digest(path)!=expected: raise ValueError(f'Evidence changed: {path}')
    return report


def projections(folder,output,limit=1500):
    import plotly.express as px
    report=checked_summary(folder)
    if report['test_evaluated'] is not False: raise ValueError('Development vectors only')
    rows=pd.read_csv(folder/('rows.csv' if (folder/'rows.csv').exists() else 'sample.csv'),keep_default_na=False)
    if rows.id.duplicated().any() or not set(rows.partition)<= {'train','reference','validation'}: raise ValueError('Invalid development identities')
    rng=np.random.default_rng(17); indices=np.sort(rng.choice(len(rows),min(limit,len(rows)),replace=False)); train=np.flatnonzero(rows.partition.isin(['train','reference']))
    if len(train)<3: raise ValueError('Missing training reference')
    output.mkdir(parents=True,exist_ok=False)
    sample=rows.iloc[indices].copy(); sample.to_csv(output/'sample.csv',index=False)
    colour='region' if 'region' in rows.columns else 'label'
    try:
        import umap
    except ImportError:
        umap=None
    completed=[]
    with np.load(folder/'vectors.npz',allow_pickle=False) as store:
        for name in store.files:
            if name.startswith('neural-') and not name.endswith('-17'): continue
            matrix=store[name]
            if len(matrix)!=len(rows) or not np.isfinite(matrix).all(): raise ValueError('Invalid vector matrix')
            reduced=PCA(n_components=min(50,matrix.shape[1],len(train)-1),random_state=17).fit(matrix[train]).transform(matrix[indices])
            if reduced.shape[1]<2: continue
            maps={'pca':reduced[:,:2], 'tsne':TSNE(n_components=2,perplexity=min(30,(len(indices)-1)/3),init='pca',learning_rate='auto',random_state=17,n_jobs=1).fit_transform(reduced)}
            if umap is not None:
                from pictoglyphml.analysis.umap_policy import legacy_umap
                maps['umap']=legacy_umap(umap.UMAP,n_components=2,n_neighbors=min(15,len(indices)-1),min_dist=.1,random_state=17,n_jobs=1).fit_transform(reduced)
            for method,xy in maps.items():
                data=sample.assign(x=xy[:,0],y=xy[:,1]); data.to_csv(output/f'{name}-{method}.csv',index=False)
                fig=px.scatter(data,x='x',y='y',color=colour,symbol='partition',hover_data=[c for c in ('id','group','material','date_start','date_end','length') if c in data],title=f'{name}: {method.upper()} — development only')
                fig.update_traces(marker={'size':6,'opacity':.7}); fig.write_html(output/f'{name}-{method}.html',include_plotlyjs=True); completed.append(f'{name}-{method}')
            print(name,'complete',flush=True)
    final={'source_summary_sha256':digest(folder/'summary.json'),'sample_rows':len(sample),'projections':completed,'seed':17,'umap_available':umap is not None,'test_evaluated':False,'limitations':['Seed 17 neural maps shown; quantitative analysis includes all three seeds. PCA trained on reference; t-SNE/UMAP descriptive joint sample. Separate axes not comparable.']}
    write_json(output/'summary.json',final); return final


def add_observations(db,folder,report,release):
    files=report['output_sha256']; result={'observations':0,'candidate_edges':0}
    if 'development-observations.jsonl' in files:
        ids={}; partitions={}; context_nodes={}
        for line in (folder/'development-observations.jsonl').open():
            row=json.loads(line); identifier=row['id']; part=row['partition']
            if identifier in ids or part not in ('train','validation'): raise ValueError('Invalid LIRE development observation')
            node=add_node(db,'LIRETranscriptionObservation',(report['release_sha256'],identifier),{'record':row,'representation':'Normalised editorial transcription, not visual sign observation','training_eligible':False})
            ids[identifier]=node; partitions[identifier]=part
            add_edge(db,node,'HAS_SOURCE_RELEASE_EVIDENCE',release,{'training_eligible':False})
            context=row['context']
            attributes=[('RecordedProvinceLabel','HAS_RECORDED_PROVINCE',context.get('region')),('RecordedMaterialLabel','HAS_RECORDED_MATERIAL',context.get('material')),('RecordedDatingInterval','HAS_RECORDED_DATING_INTERVAL',(context['date_start'],context['date_end']))]
            for kind,relation,value in attributes:
                if value is None or value=='': continue
                key=(kind,value)
                if key not in context_nodes: context_nodes[key]=add_node(db,kind,(report['release_sha256'],value),{'value':value,'source_release_sha256':report['release_sha256'],'semantics':'Publisher-recorded label or interval; no semantic entity resolution','training_eligible':False})
                add_edge(db,node,relation,context_nodes[key],{'training_eligible':False,'evidence':'LIRE recorded context'})
        relations={'linguistic':'CANDIDATE_TFIDF_TEXT_NEIGHBOUR','neural-next-17':'CANDIDATE_NEXT_TRANSFORMER_NEIGHBOUR','neural-restore-17':'CANDIDATE_RESTORE_TRANSFORMER_NEIGHBOUR'}
        with (folder/'candidate-neighbours.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                q,r=row['query_id'],row['reference_id']; rank=int(row['rank']); score=float(row['cosine'])
                if partitions[q]!='validation' or partitions[r]!='train' or not 1<=rank<=10 or not -1.00001<=score<=1.00001: raise ValueError('Invalid candidate neighbour')
                add_edge(db,ids[q],relations[row['representation']],ids[r],{'rank':rank,'cosine':score,'representation':row['representation'],'evidence_sha256':files['candidate-neighbours.csv'],'interpretation':'Computational similarity only; not established historical relationship','training_eligible':False}); result['candidate_edges']+=1
        result['observations']+=len(ids)
    if 'visual-observations.jsonl' in files:
        ids={}; partitions={}
        for line in (folder/'visual-observations.jsonl').open():
            row=json.loads(line); identifier=row['id']; part=row['partition']
            if identifier in ids or part not in ('reference','validation'): raise ValueError('Invalid visual development observation')
            node=add_node(db,'VisualDevelopmentEvidenceReference',(report['manifest_sha256'],identifier),{'record':row,'training_eligible':False,'representation':'Hiragana image plus matched reviewed context when available'})
            ids[identifier]=node; partitions[identifier]=part
            add_edge(db,node,'HAS_SOURCE_RELEASE_EVIDENCE',release,{'training_eligible':False})
        relations={'weighted_cnn':'CANDIDATE_CNN_IMAGE_NEIGHBOUR','visual_context_equal':'CANDIDATE_VISUAL_CONTEXT_NEIGHBOUR'}
        with (folder/'ranks.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['representation'] not in relations: continue
                q,r=row['id'],row['nearest_id']; score=float(row['similarity'])
                if partitions[q]!='validation' or partitions[r]!='reference' or not -1.00001<=score<=1.00001: raise ValueError('Invalid visual neighbour')
                add_edge(db,ids[q],relations[row['representation']],ids[r],{'nearest_rank':1,'cosine':score,'first_matching_label_rank':int(row['rank']),'evidence_sha256':files['ranks.csv'],'interpretation':'Computational similarity only','training_eligible':False}); result['candidate_edges']+=1
        result['observations']+=len(ids)
    return result


def graph_version(parent,folders,output):
    if output.exists(): raise FileExistsError(output)
    parent=parent.resolve(strict=True); expected=digest(parent)
    wal=Path(str(parent)+'-wal')
    if wal.exists() and wal.stat().st_size: raise ValueError('Source WAL not empty')
    verified=[(folder,checked_summary(folder),digest(folder/'summary.json')) for folder in folders]
    if any(report['test_evaluated'] is not False for _,report,_ in verified): raise ValueError('Development evidence only')
    if len({sha for _,_,sha in verified})!=len(verified): raise ValueError('Duplicate report')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.followup-kg-',dir=output.parent) as temp:
        stage=Path(temp)/'graph'; stage.mkdir(); target=stage/'knowledge-graph.sqlite3'
        with closing(sqlite3.connect(parent.as_uri()+'?mode=ro',uri=True)) as src, closing(sqlite3.connect(target)) as db:
            src.backup(db); db.execute('PRAGMA journal_mode=DELETE')
        with closing(sqlite3.connect(target)) as db, db:
            db.execute('PRAGMA foreign_keys=ON'); verify_database(db); before=counts(db); observation_imports={}
            for folder,report,sha in verified:
                release_sha=report.get('release_sha256',report.get('manifest_sha256'))
                if not isinstance(release_sha,str) or len(release_sha)!=64: raise ValueError('Missing release evidence')
                release=add_node(db,'FollowupReleaseEvidence',(sha,),{'release_sha256':release_sha,'source_summary_sha256':sha,'training_eligible':False})
                run=add_node(db,'FollowupDevelopmentRun',(sha,),{'source_path':str(folder),'summary_sha256':sha,'report':report,'training_eligible':False,'test_evaluated':False})
                add_edge(db,run,'EVALUATES_FROZEN_EVIDENCE',release,{'training_eligible':False})
                observation_imports[str(folder)]=add_observations(db,folder,report,release)
                filenames=[name for name in ('neighbourhood.csv','comparison.csv','validation-replay.csv') if name in report['output_sha256']]
                if not filenames: raise ValueError('Missing supported measurement table')
                for filename in filenames:
                    table=pd.read_csv(folder/filename)
                    for i,row in enumerate(table.to_dict('records')):
                        measurement=add_node(db,'FollowupDevelopmentMeasurement',(sha,filename,i),{'metrics':row,'table_sha256':digest(folder/filename),'training_eligible':False,'interpretation':'Aggregate exploratory computational measurement, not historical fact'})
                        add_edge(db,run,'HAS_FOLLOWUP_MEASUREMENT',measurement,{'training_eligible':False})
            verify_database(db); final=counts(db)
        if digest(parent)!=expected or (wal.exists() and wal.stat().st_size) or any(digest(folder/'summary.json')!=sha for folder,_,sha in verified): raise ValueError('Source evidence changed')
        for folder,_,_ in verified: checked_summary(folder)
        report={'parent_sha256':expected,'input_summary_sha256':{str(f):sha for f,_,sha in verified},'before':before,'after':final,'observation_imports':observation_imports,'graph_sha256':digest(target),'training_eligible':False,'test_evaluated':False,'limitations':['Development evidence, recorded metadata and candidate computational neighbours only. No historical relationships asserted or cross-corpus entities paired.']}
        write_json(stage/'summary.json',report)
        if output.exists(): raise FileExistsError(output)
        stage.rename(output)
    return report


def notebook(master,output,folders):
    import nbformat
    master=master.resolve(strict=True)
    if output.exists() or output.resolve()==master: raise ValueError('Create a separate private notebook copy')
    source=nbformat.read(master,as_version=4)
    entries=[]
    for folder in folders:
        folder=folder.resolve(strict=True); name='summary.json' if (folder/'summary.json').is_file() else 'configuration.json'
        files={name:digest(folder/name)}
        for csv_name in ('summary.csv','neighbourhood.csv','comparison.csv','test-results.csv','test-summary.csv','bootstrap-comparison.csv','validation-replay.csv','fold-replay.csv','fold-results.csv'):
            if (folder/csv_name).is_file(): files[csv_name]=digest(folder/csv_name)
        entries.append({'folder':str(folder),'report_file':name,'files':files})
    source.cells.append(nbformat.v4.new_markdown_cell('## 16. Frozen follow-up evidence\n\nRead-only results, checkpoint and neighbourhood analysis. Development and internal holdout results are labelled separately. No new training is launched by these cells.'))
    code='''from pathlib import Path
import hashlib, json
import pandas as pd
from IPython.display import display, Markdown, FileLink
entries = ENTRY_LITERAL
for entry in entries:
    folder = Path(entry['folder'])
    summary_path = folder / entry['report_file']
    if not summary_path.is_file():
        print('PENDING:', folder)
        continue
    for name, checksum in entry['files'].items():
        with (folder / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == checksum
    report = json.loads(summary_path.read_text())
    display(Markdown('### ' + folder.name))
    print('Test evaluated:', report.get('test_evaluated', 'not recorded'))
    for name, checksum in report.get('output_sha256', {}).items():
        with (folder / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == checksum
    for name in ('summary.csv', 'neighbourhood.csv', 'comparison.csv', 'test-results.csv', 'test-summary.csv', 'bootstrap-comparison.csv', 'validation-replay.csv', 'fold-replay.csv', 'fold-results.csv'):
        if (folder / name).is_file():
            display(pd.read_csv(folder / name))
    display(report)
    for path in sorted(folder.glob('*.html')):
        display(FileLink(str(path)))
'''.replace('ENTRY_LITERAL',repr(entries))
    source.cells.append(nbformat.v4.new_code_cell(code))
    for cell in source.cells:
        if cell.cell_type=='code': cell.outputs=[]; cell.execution_count=None
    output.parent.mkdir(parents=True,exist_ok=True); nbformat.validate(source); nbformat.write(source,output)
    return {'source_notebook_sha256':digest(master),'output':str(output),'cells':len(source.cells),'executed':False}


def execute_notebook(source,output,repo):
    import ast
    import nbformat
    import sys
    from nbclient import NotebookClient
    from ipykernel.kernelspec import install
    if output.exists() or output.resolve()==source.resolve(): raise ValueError('Execution requires a fresh private output')
    book=nbformat.read(source,as_version=4)
    for cell in book.cells:
        if cell.cell_type!='code': continue
        tree=ast.parse(cell.source)
        for item in ast.walk(tree):
            if isinstance(item,ast.Assign):
                for target in item.targets:
                    if isinstance(target,ast.Name) and (target.id.startswith('RUN_') or target.id in ('HASH_LIBRARY_IMAGES','RESUME_CROSS_VALIDATION')) and not (isinstance(item.value,ast.Constant) and item.value.value is False):
                        raise ValueError(f'Notebook execution switch is not explicitly disabled: {target.id}')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pictoglyph-notebook-kernel-') as temp:
        install(prefix=temp,kernel_name='pictoglyph-followup',display_name='PictoGlyph follow-up')
        kernel=Path(temp)/'share/jupyter/kernels/pictoglyph-followup/kernel.json'; spec=read_json(kernel)
        if Path(spec['argv'][0]).resolve()!=Path(sys.executable).resolve(): raise ValueError('Kernel interpreter mismatch')
        previous=os.environ.get('JUPYTER_PATH'); os.environ['JUPYTER_PATH']=str(Path(temp)/'share/jupyter')+(os.pathsep+previous if previous else '')
        try:
            client=NotebookClient(book,kernel_name='pictoglyph-followup',timeout=600,resources={'metadata':{'path':str(repo.resolve(strict=True))}})
            try:
                client.execute()
            except BaseException:
                nbformat.write(book,output.with_name(output.stem+'-partial.ipynb')); raise
            nbformat.write(book,output)
        finally:
            if previous is None: os.environ.pop('JUPYTER_PATH',None)
            else: os.environ['JUPYTER_PATH']=previous
    return {'executed':True,'source_notebook_sha256':digest(source),'executed_notebook_sha256':digest(output),'output':str(output),'cells':len(book.cells)}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('projections'); a.add_argument('--source',type=Path,required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('graph'); a.add_argument('--parent',type=Path,required=True); a.add_argument('--sources',type=Path,nargs='+',required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('notebook'); a.add_argument('--master',type=Path,required=True); a.add_argument('--sources',type=Path,nargs='+',required=True); a.add_argument('--output',type=Path,required=True)
    a=sub.add_parser('execute-notebook'); a.add_argument('--source',type=Path,required=True); a.add_argument('--output',type=Path,required=True); a.add_argument('--repo',type=Path,required=True)
    a=p.parse_args()
    if a.action=='projections': result=projections(a.source,a.output)
    elif a.action=='graph': result=graph_version(a.parent,a.sources,a.output)
    elif a.action=='notebook': result=notebook(a.master,a.output,a.sources)
    else: result=execute_notebook(a.source,a.output,a.repo)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
