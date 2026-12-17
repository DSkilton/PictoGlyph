"""Inspect completed audit summaries and committed exploratory queue rows without modifying source data."""
from __future__ import annotations
import csv
import json
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pictoglyphml.analysis import observation_eda as eda


def audit_details(report):
    if report.get('status') != 'LIBRARY_COVERAGE_AUDIT':
        raise ValueError('Expected a completed library coverage audit')
    n = int(report['counts'].get('hashed_image', 0))
    unique = int(report['unique_hashed_images'])
    indexed = int(report['unique_hashed_images_with_indexed_vector'])
    if not 0 <= indexed <= unique <= n:
        raise ValueError('Inconsistent audit totals')
    rows = [{'collection': name, 'hashed_occurrences': int(counts.get('hashed_image', 0)), 'indexed_occurrences': int(counts.get('matched_image_occurrences', 0)), 'reserved_occurrences': int(counts.get('reserved_image', 0)), 'pending_members': int(counts.get('nested_or_unsupported_pending', 0)), 'parquet_candidate_rows': int(counts.get('parquet_candidate_rows', 0))} for name, counts in report['collections'].items()]
    frame = pd.DataFrame(rows).sort_values('hashed_occurrences', ascending=False).reset_index(drop=True)
    frame['hashed_share'] = frame['hashed_occurrences'] / n if n else np.nan
    frame['indexed_occurrence_share'] = frame['indexed_occurrences'].div(frame['hashed_occurrences'].replace(0, np.nan))
    totals = pd.DataFrame({'measure': ['Hashed occurrences', 'Unique hashes', 'Extra exact-byte occurrences', 'Indexed unique hashes', 'Unmatched unique hashes'], 'count': [n, unique, n-unique, indexed, unique-indexed]})
    figures = {}
    if n:
        fig, ax = eda.chart('Exact-byte duplication in the hashed subset', 'Share of hashed occurrences', '')
        ax.barh(['Hashed subset'], [unique/n], label='Unique hashes'); ax.barh(['Hashed subset'], [(n-unique)/n], left=[unique/n], label='Extra occurrences'); ax.set_xlim(0,1); ax.legend(); figures['duplicates'] = fig
        sizes = frame.loc[frame.hashed_occurrences > 0, 'hashed_occurrences'].to_numpy()
        fig, ax = eda.chart('Collection concentration — not sign-class imbalance', 'Share of collections, largest first', 'Share of hashed occurrences'); ax.plot(np.r_[0,np.arange(1,len(sizes)+1)/len(sizes)], np.r_[0,np.cumsum(sizes)/sizes.sum()]); ax.plot([0,1],[0,1],'--',label='Equal collection sizes'); ax.legend(); figures['collection_concentration'] = fig
        fig, ax = eda.chart('Collection rank–frequency', 'Collection rank', 'Hashed occurrences'); ax.plot(np.arange(1,len(sizes)+1),sizes,marker='.'); ax.set_yscale('log'); figures['collection_long_tail'] = fig
        top=frame.loc[frame.hashed_occurrences>0].head(20).iloc[::-1]; fig,ax=eda.chart('Indexed occurrence coverage by collection at audit time', 'Share of hashed occurrences', ''); ax.barh(top.collection,top.indexed_occurrence_share); ax.set_xlim(0,1); figures['collection_indexed_share']=fig
    return figures, totals, frame


def queue_sample(path, limit=2000):
    """Read committed rows from one short read transaction; SHA order yields deterministic hash-based sampling."""
    path=Path(path).resolve(strict=True)
    if limit < 1: raise ValueError('Sample limit must be positive')
    with closing(sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=15)) as db:
        db.execute('PRAGMA query_only=ON'); db.execute('BEGIN')
        total=db.execute('SELECT COUNT(*) FROM records').fetchone()[0]
        rows=db.execute('SELECT sha, metadata, vector FROM records ORDER BY sha LIMIT ?', (limit,)).fetchall()
        db.rollback()
    records=[]; vectors=[]
    for sha, metadata, vector in rows:
        row=json.loads(metadata); v=np.frombuffer(vector,dtype='<f4')
        if row.get('image_sha256')!=sha or v.shape!=(768,) or not np.isfinite(v).all(): raise ValueError('Invalid queue record or vector')
        records.append(row); vectors.append(v.copy())
    return total, pd.DataFrame(records), np.stack(vectors) if vectors else np.empty((0,768),dtype=np.float32)


def queue_figures(records, vectors):
    if records.empty: return {}, {}
    figures={'sample_collections':eda.horizontal('Exploratory queue sample by collection (not the whole library)', Counter(records['collection']))}
    fields=[k for k in ['width','height'] if k in records]
    numeric=records[fields].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    if len(fields)==2:
        valid=numeric.dropna(); valid=valid[(valid>0).all(axis=1)]
        if not valid.empty:
            fig,ax=eda.chart('Exploratory image dimensions','Width (pixels)','Height (pixels)'); ax.scatter(valid.width,valid.height,s=9,alpha=.45); ax.set_xscale('log');ax.set_yscale('log');figures['dimensions']=fig
            numeric=numeric.copy(); numeric['aspect_ratio']=numeric.width/numeric.height.where(numeric.height>0); numeric['pixel_area']=numeric.width*numeric.height
            # VIF excludes derived quantities: width, height, area and ratio are mathematically related.
    numeric_figs,vif=eda.numeric_diagnostics(numeric,fields);figures.update(numeric_figs)
    for key in ['aspect_ratio','pixel_area']:
        if key in numeric:
            vals=numeric[key].replace([np.inf,-np.inf],np.nan).dropna(); vals=vals[vals>0]
            if len(vals):
                fig,ax=eda.chart(f'{key.replace("_"," ").title()} distribution (log10 scale)',f'log10({key})','Sample images');ax.hist(np.log10(vals),bins='auto');figures[key]=fig
    norms=np.linalg.norm(np.asarray(vectors,dtype=np.float64),axis=1);fig,ax=eda.chart('Frozen embedding L2 norms','L2 norm','Sample images');ax.hist(norms,bins=np.linspace(min(.9998,float(norms.min())),max(1.0002,float(norms.max())),21));figures['embedding_norm']=fig
    return figures, {'sample_collection_counts':records.collection.value_counts().rename('sample_images').to_frame(), 'numeric_summary':numeric.describe(), 'width_height_vif':vif, 'pearson':numeric.corr(method='pearson'), 'spearman':numeric.corr(method='spearman')}


def duplicate_overlap(inventory, scratch=None, batch_size=20000):
    """Exact SHA intersections from existing CSV, using a disposable disk index; no image reads or DB writes."""
    with TemporaryDirectory(prefix='pg-overlap-',dir=scratch) as tmp, closing(sqlite3.connect(Path(tmp)/'membership.sqlite3')) as db:
        db.execute('PRAGMA temp_store=FILE'); db.execute('CREATE TABLE membership (sha TEXT NOT NULL, collection TEXT NOT NULL, occurrences INTEGER NOT NULL, PRIMARY KEY(sha,collection)) WITHOUT ROWID')
        batch=[]
        with Path(inventory).open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not {'sha256','collection','status'}<=set(reader.fieldnames or []): raise ValueError('Unexpected audit columns')
            for r in reader:
                if r['status']!='hashed_image': continue
                sha=r['sha256']; name=r['collection']
                if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha) or not name: raise ValueError('Invalid hashed inventory row')
                batch.append((sha,name,1))
                if len(batch)>=batch_size:
                    db.executemany('INSERT INTO membership VALUES (?,?,?) ON CONFLICT(sha,collection) DO UPDATE SET occurrences=occurrences+1',batch);db.commit();batch.clear()
            if batch: db.executemany('INSERT INTO membership VALUES (?,?,?) ON CONFLICT(sha,collection) DO UPDATE SET occurrences=occurrences+1',batch);db.commit()
        within=pd.read_sql_query('SELECT collection,COUNT(*) AS unique_hashes,SUM(occurrences) AS occurrences,SUM(occurrences-1) AS extra_occurrences FROM membership GROUP BY collection ORDER BY occurrences DESC',db)
        shared=pd.read_sql_query('SELECT a.collection AS collection_a,b.collection AS collection_b,COUNT(*) AS shared_hashes FROM membership a JOIN membership b ON a.sha=b.sha AND a.collection<b.collection GROUP BY a.collection,b.collection ORDER BY shared_hashes DESC',db)
    return within, shared


def overlap_figures(within,shared,limit=15):
    names=within.collection.head(limit).tolist(); n=len(names)
    if not n:return {}
    totals=within.set_index('collection').unique_hashes.to_dict(); matrix=pd.DataFrame(0,index=names,columns=names,dtype='int64')
    for name in names: matrix.loc[name,name]=totals[name]
    for r in shared.itertuples(index=False):
        if r.collection_a in names and r.collection_b in names: matrix.loc[r.collection_a,r.collection_b]=matrix.loc[r.collection_b,r.collection_a]=r.shared_hashes
    sizes=np.array([totals[x] for x in names]); denominator=sizes[:,None]+sizes[None,:]-matrix.to_numpy(); jaccard=np.divide(matrix.to_numpy(),denominator,out=np.zeros((n,n),dtype=float),where=denominator>0)
    fig,ax=plt.subplots(figsize=(12,9),layout='constrained');im=ax.imshow(jaccard,vmin=0,vmax=1);ax.set_xticks(range(n),names,rotation=65,ha='right',fontsize=8);ax.set_yticks(range(n),names,fontsize=8);ax.set_title('Exact-byte overlap (Jaccard) — largest collections');fig.colorbar(im,ax=ax);return {'cross_collection_jaccard':fig}
