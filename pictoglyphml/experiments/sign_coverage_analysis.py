"""Measure missing and rare source-specific sign references without merging scripts or aliases."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output, finish, write_csv, digest
from pictoglyphml.experiments.research_source_common import completed_report, read_jsonl, source_id, recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection


def measure(catalogue, observations, threshold):
    """Count graph references within a named catalogue, not independent verified image samples."""
    if type(threshold) is not int or threshold < 1:
        raise ValueError('Rare threshold must be a positive integer')
    keys = set(); counts = Counter(); unknown = Counter(); seen = set()
    artefacts = defaultdict(set); declared_hashes = defaultdict(set)
    for row in catalogue:
        key = (source_id(row['namespace']),source_id(row['sign_id']))
        if key in keys:
            raise ValueError(f'Duplicate catalogue entry: {key}')
        keys.add(key)
    for row in observations:
        namespace=source_id(row['namespace']); obs=source_id(row['observation_id']); unique=(namespace,source_id(row['source']),obs)
        if unique in seen:
            raise ValueError(f'Duplicate observation: {unique}')
        seen.add(unique)
        if row.get('evidence_type') != 'SOURCE_GRAPH_REFERENCE':
            raise ValueError('Unsupported evidence type; do not combine image and graph evidence')
        if row.get('sign_id') is None:
            unknown[(namespace,'MISSING_ID')]+=1; continue
        key=(namespace,source_id(row['sign_id']))
        if key not in keys or row.get('identity_status')!='EXACT_CATALOGUE_REFERENCE':
            unknown[key]+=1; continue
        counts[key]+=1
        for a in row.get('artefact_ids',[]):
            try: artefacts[key].add(source_id(a))
            except ValueError: pass
        h=row.get('source_declared_image_sha256')
        if isinstance(h,str) and len(h)==64 and all(c in '0123456789abcdef' for c in h):
            declared_hashes[key].add(h)
    result=[]
    for namespace,sign in sorted(keys):
        key=(namespace,sign); n=counts[key]
        result.append((namespace,sign,n,len(artefacts[key]),len(declared_hashes[key]),'NO_GRAPH_REFERENCE' if not n else 'RARE_GRAPH_REFERENCE' if n<=threshold else 'MORE_THAN_THRESHOLD'))
    return result,unknown


def analyse(source, output, threshold=10):
    """Read a verified catalogue release and publish its graph-reference coverage."""
    source=Path(source).resolve(strict=True)
    summary,paths,hashes=completed_report(source,['catalogue.jsonl','observations.jsonl'])
    catalogue=read_jsonl(paths['catalogue.jsonl']); observations=read_jsonl(paths['observations.jsonl'])
    if not catalogue or len(catalogue)!=summary['catalogue_entries'] or len(observations)!=summary['observations']:
        raise ValueError('Catalogue report row count mismatch or empty catalogue')
    rows,unknown=measure(catalogue,observations,threshold)
    output=new_output(output,source)
    write_csv(output/'sign_coverage.csv',['namespace','sign_id','graph_references','distinct_source_artefact_ids','distinct_declared_image_hashes','status'],rows)
    write_csv(output/'unresolved_observations.csv',['namespace','sign_id_or_reason','references'],[(ns,k,n) for (ns,k),n in sorted(unknown.items())])
    statuses=['NO_GRAPH_REFERENCE','RARE_GRAPH_REFERENCE','MORE_THAN_THRESHOLD']; namespaces=sorted({r[0] for r in rows})
    counts=Counter((r[0],r[-1]) for r in rows)
    figures=FigureCollection(output)
    figures.bars('coverage_by_catalogue','Graph-reference coverage by catalogue',namespaces,{s:[counts[(ns,s)] for ns in namespaces] for s in statuses},stacked=True,ylabel='Catalogue entries')
    top=sorted(rows,key=lambda r:(-r[2],r[0],r[1]))[:20]
    figures.bars('most_referenced','Twenty most-referenced catalogue signs',[f'{r[0]}:{r[1]}' for r in top],{'Graph references':[r[2] for r in top]})
    recheck(source,hashes)
    return finish(output,figures,'Source catalogue sign coverage',['A missing reference means none in this supplied graph table; it does not establish absence from all PictoGlyph data.','A rare reference has 1 to the selected threshold inclusive. Source artefact IDs and declared image hashes are not verified physical images.','Do not use the counts as training eligibility or as cross-script label equivalence.'],{'schema_version':1,'source':str(source),'inputs':hashes,'threshold':threshold,'catalogue_entries':len(rows),'graph_references':sum(r[2] for r in rows),'status_counts':dict(Counter(r[-1] for r in rows)),'unresolved_references':sum(unknown.values()),'code_sha256':digest(__file__)})


def main():
    """Run the graph-reference coverage experiment on one catalogue report."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--rare-threshold',type=int,default=10)
    args=parser.parse_args();analyse(args.source,args.output,args.rare_threshold)


if __name__=='__main__':
    main()
