"""Measure exact byte duplicates across sources without removing any records."""
import argparse
import csv
from collections import Counter
from itertools import groupby, combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from pictoglyphml.experiments.inventory_common import VALID, inventory, new_output, finish, write_csv, database_arguments, digest
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def overlaps(conn):
    """Stream SHA-256 groups and count shared distinct hashes for every source pair."""
    sizes=Counter();pairs=Counter();within=Counter();totals=Counter()
    rows=conn.execute(f"SELECT sha256,source,count(*) FROM inventory_images WHERE {VALID} AND sha256 IS NOT NULL AND length(sha256)=64 GROUP BY sha256,source ORDER BY sha256,source")
    for _, group in groupby(rows,key=lambda r:r[0]):
        members=[(s,n) for _,s,n in group]; copies=sum(n for s,n in members)
        totals['distinct_hashes']+=1;totals['hashed_records']+=copies
        if copies>1:
            totals['duplicate_groups']+=1;totals['duplicate_records']+=copies;totals['additional_copies']+=copies-1;sizes[copies]+=1
        if len(members)>1:totals['cross_source_groups']+=1
        for source,n in members:
            within[source]+=n-1
        for (a,_),(b,_) in combinations(members,2):pairs[(a,b)]+=1
    return totals,sizes,pairs,within


def exported_groups(exact,perceptual):
    """Summarise global exported groups without claiming source-level overlap."""
    sizes=Counter(); totals=Counter()
    with Path(exact).open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            n=int(r['copies']);sizes[n]+=1;totals['duplicate_groups']+=1;totals['duplicate_records']+=n;totals['additional_copies']+=n-1
    with Path(perceptual).open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            totals['matching_phash_groups']+=1;totals['phash_candidate_records']+=int(r['images'])
    return totals,sizes,Counter(),Counter()


def analyse(output,database=None,delta=None,exact=None,perceptual=None):
    """Build source overlaps from SQLite or global totals from prior reports."""
    output=new_output(output,database,delta,exact,perceptual)
    if exact:
        totals,sizes,pairs,within=exported_groups(exact,perceptual);provenance={'exact_sha256':digest(exact),'perceptual_sha256':digest(perceptual)}
    else:
        with inventory(database,delta) as (conn,stamps):
            totals,sizes,pairs,within=overlaps(conn);provenance={'inventory_stamps':stamps}
            totals['valid_records_without_hash']=conn.execute(f'SELECT count(*) FROM inventory_images WHERE {VALID} AND (sha256 IS NULL OR length(sha256)!=64)').fetchone()[0]
    write_csv(output/'duplicate_group_sizes.csv',['copies','groups'],sorted(sizes.items()))
    write_csv(output/'source_overlap.csv',['source_a','source_b','shared_distinct_hashes'],[(a,b,n) for (a,b),n in sorted(pairs.items())])
    write_csv(output/'within_source_duplicates.csv',['source','additional_copies'],sorted(within.items()))
    figures=FigureCollection(output)
    bins=['2','3–5','6–10','11–100','101+']; counts=[sum(v for k,v in sizes.items() if lo<=k<=hi) for lo,hi in [(2,2),(3,5),(6,10),(11,100),(101,float('inf'))]]
    figures.bars('duplicate_sizes','Exact duplicate group sizes',bins,{'Groups':counts},xlabel='Copies per SHA-256')
    if pairs:
        ranking=Counter()
        for (a,b),n in pairs.items():ranking[a]+=n;ranking[b]+=n
        labels=[s for s,_ in ranking.most_common(12)];matrix=np.zeros((len(labels),len(labels)));np.fill_diagonal(matrix,np.nan)
        for i,a in enumerate(labels):
            for j,b in enumerate(labels):
                if i!=j:matrix[i,j]=pairs[tuple(sorted((a,b)))]
        fig,ax=plt.subplots(figsize=(12,10),layout='constrained');im=ax.imshow(np.log1p(matrix),cmap='viridis');ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels);plt.setp(ax.get_xticklabels(),rotation=60,ha='right');fig.colorbar(im,ax=ax,label='log(1 + shared distinct hashes)');ax.set_title('Cross-source exact overlap')
        graph=go.Figure(go.Heatmap(z=matrix.tolist(),x=labels,y=labels,hoverongaps=False,colorbar={'title':'Shared hashes'}));graph.update_yaxes(autorange='reversed');figures.save('source_overlap','Cross-source exact overlap',fig,graph,'Static colour scale is log transformed; interactive values are raw counts. Diagonal omitted. Top 12 sources by pair-count sum.')
    return finish(output,figures,'Duplicate analysis',['SHA-256 equality identifies identical bytes, not identical archaeological objects. No files or metadata were deleted.','Matching perceptual hashes are only review candidates; no near-neighbour search.','Global CSV reports do not contain source membership.' if exact else 'Source overlap is calculated from distinct shared SHA-256 groups, not perceptual similarity.'],dict(provenance,**totals,mode='GLOBAL_REPORTS' if exact else 'DATABASE'))


def main():
    """Run duplicate analysis."""
    p=database_arguments(argparse.ArgumentParser(description=__doc__));p.add_argument('--exact',type=Path);p.add_argument('--perceptual',type=Path)
    a=p.parse_args()
    if bool(a.exact)!=bool(a.perceptual):p.error('Provide both global reports')
    analyse(a.output,None if a.exact else a.database,a.delta,a.exact,a.perceptual)


if __name__=='__main__':main()
