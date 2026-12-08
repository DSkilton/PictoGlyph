"""Stage TWKM sign identities and graph references in a common research format."""
import argparse
from collections import Counter
from pathlib import Path
from pictoglyphml.experiments.inventory_common import new_output, finish, write_csv, digest
from pictoglyphml.experiments.research_source_common import completed_report, read_jsonl, write_jsonl, source_id, recheck
from pictoglyphml.experiments.visualisation_charts import FigureCollection

NAMESPACE = 'maya:twkm:sign_no'


def stage(signs, graphs):
    """Link exact graph identifiers to catalogue signs without inferring readings."""
    catalogue = []; observations = []; issues = []; keys = set(); graph_ids = set()
    for row in signs:
        record = row['record']; key = source_id(record['sign_no'])
        if key in keys:
            raise ValueError(f'Duplicate catalogue sign: {key}')
        keys.add(key)
        catalogue.append(dict(namespace=NAMESPACE, sign_id=key, script='Maya hieroglyphic', language=None, source_table='signs', source_row=row['row_index'], source_record=record))
    for row in graphs:
        record = row['record']; gid = source_id(record['graph_no'])
        if gid in graph_ids:
            raise ValueError(f'Duplicate graph: {gid}')
        graph_ids.add(gid)
        value = record.get('sign_no')
        try:
            key = source_id(value)
        except ValueError:
            key = None
        if key not in keys:
            issues.append((gid, key, 'UNRESOLVED_SIGN'))
        arts = record.get('artefact_ids')
        observations.append(dict(namespace=NAMESPACE, sign_id=key, observation_id=gid, source='TWKM graphs', source_row=row['row_index'], evidence_type='SOURCE_GRAPH_REFERENCE', identity_status='EXACT_CATALOGUE_REFERENCE' if key in keys else 'UNRESOLVED', artefact_ids=arts if isinstance(arts, list) else [], source_declared_image_sha256=record.get('image_sha256'), image_sha256=None, drawing_license=record.get('drawing_license'), variant=record.get('variant')))
    return catalogue, observations, issues


def analyse(source, output):
    """Produce a catalogue and graph evidence report from the completed Maya adapter."""
    source = Path(source).resolve(strict=True)
    summary, paths, hashes = completed_report(source, ['signs.jsonl', 'graphs.jsonl', 'relationships.csv'])
    signs = read_jsonl(paths['signs.jsonl']); graphs = read_jsonl(paths['graphs.jsonl'])
    if summary['table_rows']['signs'] != len(signs) or summary['table_rows']['graphs'] != len(graphs):
        raise ValueError('Source row counts differ from summary')
    catalogue, observations, issues = stage(signs, graphs)
    output = new_output(output, source)
    write_jsonl(output/'catalogue.jsonl', catalogue)
    write_jsonl(output/'observations.jsonl', observations)
    write_csv(output/'issues.csv', ['graph_no','sign_no','status'], issues)
    counts = Counter(o['identity_status'] for o in observations)
    coverage = Counter(o['sign_id'] for o in observations if o['identity_status']=='EXACT_CATALOGUE_REFERENCE')
    figures = FigureCollection(output)
    figures.bars('catalogue_graph_coverage', 'TWKM catalogue graph references', ['Has graph reference','No graph reference'], {'Catalogue entries':[len(coverage),len(catalogue)-len(coverage)]})
    figures.bars('graph_links','TWKM graph link status',list(counts),{'Graph records':list(counts.values())})
    recheck(source, hashes)
    return finish(output, figures, 'Maya sign catalogue staging', ['Graph records are source references, not verified physical image occurrences. No training or database import approval.','Unresolved references in the original TWKM report are retained there, including decipherment references. No new language or reading is inferred.'], {'schema_version':1,'inputs':hashes,'source_report':str(source),'catalogue_entries':len(catalogue),'observations':len(observations),'status':dict(counts),'issues':len(issues),'code_sha256':digest(__file__)})


def main():
    """Stage a completed TWKM adapter result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); analyse(args.source,args.output)


if __name__ == '__main__':
    main()
