"""Profile the prepared image inventory using bounded-memory SQL aggregates."""
import argparse
import csv
from pathlib import Path

from pictoglyphml.experiments.inventory_common import VALID, inventory, source_counts, new_output, finish, write_csv, digest, database_arguments
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def dimension_groups(conn):
    """Count dimensions, aspect ratios and contrast in fixed bins."""
    fields = {'width':'width','height':'height','aspect_ratio':'1.0*width/NULLIF(height,0)','contrast':'contrast','edge_energy':'edge_energy'}
    edges = {'width':[16,32,64,128,256,512,1024,2048,4096],'height':[16,32,64,128,256,512,1024,2048,4096],'aspect_ratio':[.25,.5,1,2,4,8],'contrast':[5,10,20,40,80,128],'edge_energy':[1,2,5,10,20,40,80]}
    expressions=[]
    labels=[]
    for name, field in fields.items():
        clauses = [f'WHEN ({field}) IS NULL THEN 0'] + [f'WHEN ({field}) < {edge} THEN {i+1}' for i,edge in enumerate(edges[name])]
        expressions.append('CASE '+' '.join(clauses)+f' ELSE {len(edges[name])+1} END AS {name}')
        labels.append(name)
    for name,expression in zip(labels,expressions):
        values=dict(conn.execute(f'SELECT {expression},count(*) FROM inventory_images WHERE {VALID} GROUP BY 1'))
        bounds=edges[name]
        bins=['Missing',f'< {bounds[0]}']+[f'[{a}, {b})' for a,b in zip(bounds,bounds[1:])]+[f'>= {bounds[-1]}']
        for i,label in enumerate(bins):
            yield name,label,values.get(i,0)


def analyse(output,database=None,delta=None,report=None):
    """Use the full database or the previously exported source-count report."""
    output=new_output(output,database,delta,report)
    if report:
        groups={}
        for row in csv.DictReader(Path(report).open(encoding='utf-8')):
            source=row['source']; g=groups.setdefault(source,[0,0,0,0]); n=int(row['images']);g[0]+=n
            if row['status'] in ('VALID','VALID_FIRST_FRAME'):
                g[1]+=n;g[2]+=int(row['tiny']);g[3]+=int(row['low_contrast'])
        rows=[(s,*v) for s,v in sorted(groups.items())]; hist=[]; provenance={'report_sha256':digest(report)}
    else:
        with inventory(database,delta) as (conn,stamps):
            rows=source_counts(conn);hist=list(dimension_groups(conn));provenance={'inventory_stamps':stamps}
    write_csv(output/'source_counts.csv',['source','records','valid','tiny','low_contrast'],rows)
    write_csv(output/'distributions.csv',['feature','bin','records'],hist)
    figures=FigureCollection(output)
    top=sorted(rows,key=lambda r:(-r[2],r[0]))[:15]
    figures.bars('source_counts','Valid image records by source (top 15)',[r[0] for r in top],{'Records':[r[2] for r in top]})
    figures.bars('quality_flags','Quality flags by source (top 15 by valid count)',[r[0] for r in top],{'Tiny':[r[3] for r in top],'Low contrast':[r[4] for r in top]},note='Flags can overlap; neither is a rejection rule.')
    for name in sorted({r[0] for r in hist}):
        subset=[r for r in hist if r[0]==name]
        figures.bars(name+'_distribution',name.replace('_',' ').title()+' distribution',[r[1] for r in subset],{'Records':[r[2] for r in subset]})
    return finish(output,figures,'Full inventory profile',['Counts are cumulative image records, not unique images or verified signs. First-frame validations are included.','CSV-only mode has no dimension-level distribution.' if report else 'Dimension and quality distributions use fixed bins; no raw images were loaded.'],dict(provenance,records=sum(r[1] for r in rows),valid=sum(r[2] for r in rows),tiny=sum(r[3] for r in rows),low_contrast=sum(r[4] for r in rows),sources=len(rows),mode='SOURCE_REPORT' if report else 'DATABASE'))


def main():
    """Run the inventory profile."""
    p=database_arguments(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--report',type=Path,help='Use image_validation.csv instead of SQLite')
    a=p.parse_args();analyse(a.output,None if a.report else a.database,a.delta,a.report)


if __name__=='__main__':main()
