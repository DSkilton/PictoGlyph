"""Freeze a reviewed cohort with group/hash-disjoint 80/10/10 partitions."""
from __future__ import annotations
import argparse, csv, hashlib, json, shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def split(snapshot, cohort, seed=2026):
    lookup={str(r['id']):r for r in snapshot['records']}
    if len(lookup)!=len(snapshot['records']) or not snapshot.get('profile_key'): raise ValueError('Invalid snapshot')
    required=('observation_id','revision','group','label','reviewer','evidence')
    if not cohort or any(not all(str(r.get(k,'')).strip() for k in required) for r in cohort): raise ValueError('Reviewed ID, revision, globally scoped group, namespaced label and evidence required')
    cohort=sorted(({k:str(r[k]) for k in required} for r in cohort),key=lambda r:r['observation_id'])
    if len({r['observation_id'] for r in cohort})!=len(cohort): raise ValueError('Duplicate IDs')
    parents=list(range(len(cohort))); owners={}; crops=set()
    def find(i):
        while parents[i]!=i: parents[i]=parents[parents[i]]; i=parents[i]
        return i
    for i,c in enumerate(cohort):
        r=lookup[c['observation_id']]
        if str(r['revision'])!=c['revision']: raise ValueError('Revision changed')
        for key in ('source_sha256','crop_sha256'):
            v=r[key]
            if len(v)!=64 or any(ch not in '0123456789abcdef' for ch in v): raise ValueError('Invalid source/crop hash')
        if r['crop_sha256'] in crops: raise ValueError('Resolve duplicate crops before split')
        crops.add(r['crop_sha256'])
        for key,value in [('group',c['group']),('source',r['source_sha256'])]:
            token=(key,value)
            if token in owners: parents[find(i)]=find(owners[token])
            else: owners[token]=i
    blocks=defaultdict(list)
    for i in range(len(cohort)): blocks[find(i)].append(i)
    if len(blocks)<3: raise ValueError('At least three independent components required')
    # Search seeded group assignments, balancing size and class distributions, without breaking groups.
    rng=np.random.default_rng(seed); groups=list(blocks.values()); labels=sorted({r['label'] for r in cohort}); li={x:i for i,x in enumerate(labels)}
    counts=[Counter(li[cohort[i]['label']] for i in g) for g in groups]; totals=np.bincount([li[r['label']] for r in cohort],minlength=len(labels)); sizes=np.array([len(g) for g in groups]); target=np.array([.8,.1,.1]); best=None
    for _ in range(8):
        order=rng.permutation(len(groups)); assigned=np.zeros(3,int); labelcounts=np.zeros((3,len(labels)),int); dest=np.zeros(len(groups),int)
        for j in order:
            indices=np.array(list(counts[j])); values=np.array(list(counts[j].values())); prev=labelcounts[:,indices]-target[:,None]*totals[indices]
            sizecost=(assigned+sizes[j]-target*len(cohort))**2-(assigned-target*len(cohort))**2
            lc=((prev+values)**2-prev**2)/np.maximum(totals[indices],1)
            k=int(np.argmin(sizecost/max(len(cohort),1)+lc.sum(1))); dest[j]=k; assigned[k]+=sizes[j]; labelcounts[k,indices]+=values
        if (assigned==0).any(): continue
        unsupported=int(labelcounts[1:,labelcounts[0]==0].sum()); score=float(np.abs(assigned-target*len(cohort)).sum()/len(cohort)+np.abs(labelcounts-target[:,None]*totals).sum()/len(cohort)+unsupported/len(cohort))
        if best is None or score<best[0]: best=(score,dest.copy())
    if best is None: raise ValueError('Cannot create nonempty grouped partitions; inspect cohort')
    parts=('reference','validation','test')
    for j,g in enumerate(groups):
        for i in g: cohort[i].update(partition=parts[best[1][j]],original_group=cohort[i]['group'],group=f'component-{j:07d}')
    return cohort


def freeze(snapshot_path, reviewed_path, approval_path, output, seed=2026):
    approval=read(approval_path)
    if not all(approval.get(k) is True for k in ('training_approved','groups_reviewed','reserved_mmm_excluded')) or not all(str(approval.get(k,'')).strip() for k in ('reviewer','evidence')) or approval.get('snapshot_sha256')!=sha(snapshot_path) or approval.get('reviewed_sha256')!=sha(reviewed_path): raise ValueError('Exact input approval including original reserved MMM exclusion required')
    snapshot=read(snapshot_path)
    with Path(reviewed_path).open(encoding='utf-8-sig',newline='') as f: cohort=split(snapshot,list(csv.DictReader(f)),seed)
    output=Path(output); output.mkdir(parents=True,exist_ok=False); lookup={str(r['id']):r for r in snapshot['records']}
    write_csv(output/'split.csv',cohort); shutil.copyfile(approval_path,output/'source-approval.json')
    for name,parts in [('development',{'reference','validation'}),('test',{'test'})]:
        rows=[r for r in cohort if r['partition'] in parts]; write_csv(output/f'{name}.csv',rows); dump(output/f'{name}.json',{'profile_key':snapshot['profile_key'],'records':[lookup[r['observation_id']] for r in rows]})
    counts=Counter(r['partition'] for r in cohort); train={r['label'] for r in cohort if r['partition']=='reference'}
    report={'status':'FROZEN_GROUPED_SPLIT','seed':seed,'target':[.8,.1,.1],'counts':dict(counts),'actual':{k:v/len(cohort) for k,v in counts.items()},'unsupported':{p:sum(r['label'] not in train for r in cohort if r['partition']==p) for p in ('validation','test')},'original_snapshot_sha256':sha(snapshot_path),'reviewed_sha256':sha(reviewed_path),'files':{p.name:sha(p) for p in output.iterdir()}}
    dump(output/'summary.json',report);return report


def verify_bundle(root):
    root=Path(root); report=read(root/'summary.json')
    if report.get('status')!='FROZEN_GROUPED_SPLIT': raise ValueError('Wrong bundle type')
    if any(sha(root/name)!=digest for name,digest in report['files'].items()): raise ValueError('Frozen files changed')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('snapshot','reviewed','approval','output'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',type=int,default=2026); a=p.parse_args(); print(json.dumps(freeze(a.snapshot,a.reviewed,a.approval,a.output,a.seed),indent=2))

if __name__=='__main__':main()
