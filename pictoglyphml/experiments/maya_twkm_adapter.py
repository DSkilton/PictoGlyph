"""Stage TWKM catalogue metadata and audit exact source-ID relationships."""
import argparse
import json
from collections import Counter
from pathlib import Path

from pictoglyphml.experiments.inventory_common import digest, new_output, write_csv, finish
from pictoglyphml.experiments.visualisation_charts import FigureCollection

TABLES = {'artefacts':('artefact_id',), 'bibliography':('bibliography_id',), 'concordances':('concordance_id',), 'decipherments':('decipherment_id',), 'entities':('entity_type','entity_id'), 'signs':('sign_no',), 'graphs':('graph_no',)}
FIELDS = {'artefacts':('label','type','date_start_ce','date_end_ce','material_ids','place_ids','geographic_place_id'), 'bibliography':('author','full_text','confidence_level','zotero_uri'), 'concordances':('twkm_graph_no','external_catalog_id','rights_note'), 'decipherments':('sign_no','value','confidence_level','sign_reference_resolved'), 'entities':('label','parent_id','latitude','longitude'), 'signs':('translation','catalog_url'), 'graphs':('sign_no','variant','artefact_ids','drawing_license','image_sha256','source_image_id')}


def present(value):
    """Distinguish absent values from numerical zero and false assertions."""
    return value is not None and value != '' and value != [] and value != {}


def identifier(value):
    """Retain source identifiers without trimming or case normalisation."""
    if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value):
        return str(value)
    return None


def audit(tables):
    """Audit primary IDs, field presence and exact cross-table references."""
    keys = {}; counts = []; links = []; issues = []
    for name, key_fields in TABLES.items():
        rows = tables[name]; seen = Counter()
        for index, row in enumerate(rows):
            key = tuple(identifier(row.get(k)) for k in key_fields)
            if None in key:
                issues.append((name,index,'MISSING_ID',json.dumps(key)))
            else: seen[key] += 1
        keys[name] = seen
        for key, n in seen.items():
            if n > 1: issues.append((name,'','DUPLICATE_ID',json.dumps(key)))
        for field in FIELDS[name]:
            counts.append((name,field,len(rows),sum(present(r.get(field)) for r in rows)))
    for origin, field, target in [('graphs','sign_no','signs'),('graphs','artefact_ids','artefacts'),('concordances','twkm_graph_no','graphs'),('decipherments','sign_no','signs')]:
        for index,row in enumerate(tables[origin]):
            value = row.get(field)
            values = value if isinstance(value,list) else [value]
            for item in values:
                key = identifier(item)
                if key is None:
                    if present(item): issues.append((origin,index,'UNSUPPORTED_REFERENCE',field))
                    continue
                n = keys[target][(key,)]
                links.append((origin,index,field,target,key,'EXACT_UNIQUE' if n==1 else 'AMBIGUOUS' if n>1 else 'UNRESOLVED'))
    return counts, links, issues


def analyse(source, output):
    """Read the pinned local Parquet tables without extracting image bytes."""
    import pyarrow.parquet as pq
    source=Path(source).resolve(strict=True)
    output=new_output(output, source)
    tables={}; hashes={}
    for name in TABLES:
        files=sorted((source/name).glob('*.parquet'))
        if not files: raise ValueError(f'No Parquet files for {name}')
        rows=[]
        for path in files:
            h=digest(path); hashes[str(path.relative_to(source))]=h
            parquet=pq.ParquetFile(path)
            columns=[c for c in parquet.schema_arrow.names if c!='image']
            missing=set(TABLES[name]+FIELDS[name])-set(columns)
            if missing: raise ValueError(f'{name} schema changed: {sorted(missing)}')
            if parquet.metadata.num_rows>100000 or len(rows)+parquet.metadata.num_rows>100000: raise ValueError('Unexpected table size; review source')
            for batch in parquet.iter_batches(columns=columns,batch_size=512):
                rows.extend(batch.to_pylist())
            if digest(path)!=h: raise ValueError(f'Changed input: {path}')
        tables[name]=rows
        with (output/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for index,row in enumerate(rows):
                f.write(json.dumps({'source_table':name,'row_index':index,'record':row,'trainingDataApproved':False,'databaseImportApproved':False}, ensure_ascii=False,default=str)+'\n')
    counts,links,issues=audit(tables)
    write_csv(output/'field_coverage.csv',['table','field','rows','present'],counts)
    write_csv(output/'relationships.csv',['origin_table','origin_row','field','target_table','target_id','status'],links)
    write_csv(output/'issues.csv',['table','row','status','detail'],issues)
    figures=FigureCollection(output)
    figures.bars('table_sizes','TWKM metadata and graph rows',list(tables),{'Rows':[len(v) for v in tables.values()]})
    for name in TABLES:
        c=[r for r in counts if r[0]==name]
        figures.bars(name+'_coverage',name.title()+' field coverage',[r[1] for r in c],{'Present':[r[3] for r in c],'Missing':[r[2]-r[3] for r in c]},stacked=True)
    totals=Counter(r[-1] for r in links)
    figures.bars('relationships','Exact identifier relationship audit',list(totals),{'References':list(totals.values())})
    return finish(output,figures,'TWKM metadata staging',['Source rows and identifiers retained; no database import, translation inference or training approval.','Exact unique references are candidate links, not expert-verified archaeological relationships. Non-list compound values are not parsed.','Graph image bytes are excluded. Drawing rights and other catalogue metadata rights must be checked separately.'],{'inputs':hashes,'table_rows':{n:len(v) for n,v in tables.items()},'relationship_status':dict(totals),'issues':len(issues)})


def main():
    """Stage the specified TWKM snapshot data directory."""
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyse(a.source,a.output)


if __name__=='__main__':main()
