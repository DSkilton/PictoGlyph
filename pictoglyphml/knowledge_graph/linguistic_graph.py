from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

PREFIX = 'linguistic:v1:'
SCRIPT_PROPERTIES = {'Egyptian hieroglyphs': 'Egyptian_Hieroglyphs', 'Greek': 'Greek', 'Old Persian cuneiform': 'Old_Persian', 'Cuneiform': 'Cuneiform', 'Anatolian hieroglyphs': 'Anatolian_Hieroglyphs', 'Phoenician': 'Phoenician'}
CODEPOINT = re.compile(r'U\+([0-9A-Fa-f]{4,6})')
PARTITIONS = {'train', 'validation', 'test'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def stable_id(kind, *parts):
    return PREFIX + kind + ':' + hashlib.sha256(canonical(parts).encode()).hexdigest()


def read_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'Missing required fields in {path}: {required - set(reader.fieldnames or [])}')
        yield from reader


def parse_codepoints(value):
    value = value.strip()
    if not value:
        return ()
    if value.startswith('['):
        items = json.loads(value)
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError('Expected list of explicit U+ codepoints')
    else:
        items = re.split(r'[\s,;]+', value)
    result = []
    for item in items:
        match = CODEPOINT.fullmatch(item)
        if not match:
            raise ValueError('Unsupported codepoint notation')
        point = int(match[1], 16)
        if point > 0x10FFFF or 0xD800 <= point <= 0xDFFF:
            raise ValueError('Invalid Unicode scalar')
        result.append(point)
    return tuple(result)


def reviewed_sequence(row):
    text = row['reviewed_unicode']
    raw = row['reviewed_codepoints']
    if not text.strip() or not raw.strip():
        return (), 'MISSING_REVIEW_FIELDS'
    try:
        points = parse_codepoints(raw)
        characters = parse_codepoints(text) if text.strip().startswith('U+') else tuple(map(ord, text))
    except (ValueError, TypeError):
        return (), 'UNSUPPORTED_REVIEW_NOTATION'
    if not points or points != characters:
        return (), 'REVIEW_FIELDS_DISAGREE'
    return points, 'CONSISTENT_REVIEW_FIELDS'


class Graph:
    def __init__(self, db):
        self.db = db
        self.nodes = Counter()
        self.edges = Counter()
        self.node_cache = {}

    def node(self, identity, kind, properties):
        payload = (kind, canonical(properties))
        previous = self.node_cache.get(identity)
        if previous is not None:
            if previous != payload:
                raise ValueError(f'Conflicting staged node: {identity}')
            return identity
        self.db.execute('INSERT INTO node(id,kind,properties) VALUES (?,?,?)', (identity, *payload))
        self.node_cache[identity] = payload
        self.nodes[kind] += 1
        return identity

    def edge(self, source, relation, target, properties=None):
        properties = properties or {}
        identity = stable_id('edge', source, relation, target, properties)
        cursor = self.db.execute('INSERT OR IGNORE INTO edge(id,source,relation,target,properties) VALUES (?,?,?,?,?)', (identity, source, relation, target, canonical(properties)))
        if cursor.rowcount:
            self.edges[relation] += 1
        else:
            existing = self.db.execute('SELECT source,relation,target,properties FROM edge WHERE id=?', (identity,)).fetchone()
            if existing != (source, relation, target, canonical(properties)):
                raise ValueError(f'Conflicting staged edge: {identity}')
        return identity

    def source(self, url, role, **extra):
        return self.node(stable_id('source', url, role, extra), 'LinguisticSource', {'url': url, 'role': role, **extra})


def add_unicode(graph, path, source):
    chars = {}
    scripts = {}
    required = {'candidate_id', 'codepoint', 'unicode_name', 'range_label', 'general_category', 'script', 'script_extensions', 'ucd_version', 'training_approved'}
    for row in read_csv(path, required):
        points = parse_codepoints(row['codepoint'])
        if len(points) != 1 or row['ucd_version'] != '17.0.0' or row['candidate_id'] != f"unicode:{row['codepoint']}" or points[0] in chars:
            raise ValueError(f'Invalid or repeated Unicode candidate: {row["candidate_id"]}')
        if row['training_approved'].lower() != 'false':
            raise ValueError('Unexpected candidate approval')
        point = points[0]
        identity = PREFIX + row['candidate_id']
        graph.node(identity, 'UnicodeCharacterCandidate', {**row, 'training_approved': False, 'canonical_mapping_status': 'PENDING_NAMESPACE_MAPPING'})
        chars[point] = identity
        for script in {row['script'], *row['script_extensions'].split()}:
            if script not in scripts:
                scripts[script] = graph.node(PREFIX + 'ucd-script:' + script, 'UnicodeScriptProperty', {'name': script, 'unicode_version': '17.0.0', 'not_language_assignment': True})
                graph.edge(scripts[script], 'SUPPORTED_BY', source)
        graph.edge(identity, 'HAS_UNICODE_SCRIPT', scripts[row['script']])
        for script in sorted(set(row['script_extensions'].split())):
            graph.edge(identity, 'HAS_UNICODE_SCRIPT_EXTENSION', scripts[script])
        graph.edge(identity, 'SUPPORTED_BY', source)
    if not chars:
        raise ValueError('Empty Unicode catalogue')
    return chars, scripts


def add_translation(graph, path, scripts):
    entries = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries:
        raise ValueError('Invalid translation catalogue')
    seen = set()
    for item in entries:
        if item['candidate_id'] in seen or item['kind'] not in {'TranslationKeyArtefact', 'ParallelTextWitnessGroup'} or item['training_approved'] is not False:
            raise ValueError('Unexpected translation candidate')
        seen.add(item['candidate_id'])
        root = graph.node(PREFIX + item['candidate_id'], item['kind'] + 'Candidate', {k: v for k, v in item.items() if k != 'inscription_candidates'})
        source = graph.source(item['source_url'], 'catalogue_reference')
        graph.edge(root, 'SUPPORTED_BY', source)
        if item.get('physical_material'):
            material = item['physical_material']
            material_id = graph.node(stable_id('material', material), 'MaterialCandidate', {'label': material, 'status': 'SOURCE_CATALOGUE_CANDIDATE'})
            graph.edge(root, 'HAS_REPORTED_MATERIAL', material_id, {'source_url': item['source_url'], 'status': 'PENDING_REVIEW'})
        for index, inscription in enumerate(item['inscription_candidates']):
            language, script = inscription['language'], inscription['script']
            lang_id = graph.node(stable_id('language', language), 'LanguageCandidate', {'label': language, 'status': 'PENDING_NAMESPACE_MAPPING'})
            script_id = graph.node(stable_id('script', script), 'ScriptCandidate', {'label': script, 'status': 'PENDING_NAMESPACE_MAPPING'})
            ins_id = graph.node(stable_id('inscription', item['candidate_id'], index), 'InscriptionCandidate', {'label': f'{item["label"]}: {language} / {script}', 'status': 'SOURCE_CATALOGUE_CANDIDATE', 'alignment_status': 'NOT_ACQUIRED', 'training_approved': False})
            relation = 'HAS_REPORTED_WITNESS_VERSION' if item['kind'] == 'ParallelTextWitnessGroup' else 'HAS_REPORTED_INSCRIPTION'
            graph.edge(root, relation, ins_id)
            graph.edge(ins_id, 'HAS_REPORTED_LANGUAGE', lang_id)
            graph.edge(ins_id, 'HAS_REPORTED_SCRIPT', script_id)
            graph.edge(ins_id, 'SUPPORTED_BY', source)
            property_name = SCRIPT_PROPERTIES.get(script)
            if property_name in scripts:
                graph.edge(script_id, 'CANDIDATE_UNICODE_SCRIPT_CROSSWALK', scripts[property_name], {'status': 'PENDING_REVIEW', 'basis': 'explicit provisional name crosswalk; not script identity'})
    return len(entries)


def add_modern(graph, manifest, chars, manifest_sha, report_path):
    required = {'id', 'label', 'partition', 'material', 'representation', 'source_collection', 'source_label', 'reviewed_unicode', 'reviewed_codepoints', 'identity_status', 'training_approved', 'source_url', 'licence'}
    groups = defaultdict(lambda: {'count': 0, 'materials': Counter(), 'representations': Counter(), 'statuses': Counter(), 'mappings': Counter(), 'sequences': Counter(), 'sources': set()})
    partitions = Counter()
    material_counts = Counter()
    release = graph.node(stable_id('release', manifest_sha), 'ModernReleaseReference', {'manifest_sha256': manifest_sha, 'scope': 'train partition only in staged linguistic graph', 'training_approved': False})
    for row in read_csv(manifest, required):
        partition = row['partition']
        if partition not in PARTITIONS:
            raise ValueError(f'Unexpected partition: {partition}')
        partitions[partition] += 1
        material_counts[row['material'] or 'unknown'] += 1
        if partition != 'train':
            continue
        key = (row['source_collection'], row['source_label'], row['label'])
        if not all(key):
            raise ValueError('Empty modern label namespace')
        record = groups[key]
        record['count'] += 1
        record['materials'][row['material'] or 'unknown'] += 1
        record['representations'][row['representation'] or 'unknown'] += 1
        record['statuses'][row['identity_status'] or 'unknown'] += 1
        record['sources'].add((row['source_url'], row['licence']))
        sequence, status = reviewed_sequence(row)
        record['mappings'][status] += 1
        if sequence:
            record['sequences'][sequence] += 1
    if not groups:
        raise ValueError('No train labels found')
    results = Counter()
    with report_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['collection', 'source_label', 'release_label', 'train_rows', 'mapping_status', 'reviewed_sequence', 'identity_status_counts', 'review_field_status_counts', 'material_counts'])
        for (collection, source_label, label), record in sorted(groups.items()):
            label_id = graph.node(stable_id('modern-label', manifest_sha, collection, source_label, label), 'ModernPublisherLabelReference', {'collection': collection, 'source_label': source_label, 'release_label': label, 'train_rows': record['count'], 'identity_status_counts': dict(record['statuses']), 'material_counts': dict(record['materials']), 'representation_counts': dict(record['representations']), 'training_approved': False})
            graph.edge(release, 'HAS_TRAIN_LABEL_REFERENCE', label_id)
            for url, licence in sorted(record['sources']):
                if url:
                    graph.edge(label_id, 'SUPPORTED_BY', graph.source(url, 'modern_manifest_source', licence=licence))
            sequences = record['sequences']
            status = 'REVIEW_REQUIRED'
            rendered = ''
            if len(sequences) == 1 and sum(sequences.values()) == record['count']:
                sequence = next(iter(sequences))
                rendered = ' '.join(f'U+{cp:04X}' for cp in sequence)
                if all(cp in chars for cp in sequence):
                    if len(sequence) == 1:
                        target = chars[sequence[0]]
                    else:
                        target = graph.node(stable_id('sequence', sequence), 'UnicodeSequenceCandidate', {'codepoints': rendered, 'not_single_character': True, 'training_approved': False})
                        for index, cp in enumerate(sequence):
                            graph.edge(target, 'HAS_ORDERED_CODEPOINT', chars[cp], {'index': index})
                    graph.edge(label_id, 'CANDIDATE_REVIEWED_UNICODE_MAPPING', target, {'status': 'PENDING_NAMESPACE_AND_REVIEW_VALIDATION', 'manifest_sha256': manifest_sha, 'basis': 'all train rows agree in both explicit review fields'})
                    status = 'CONSISTENT_CANDIDATE_MAPPING'
                else:
                    status = 'CODEPOINT_NOT_IN_CATALOGUE'
            elif len(sequences) > 1:
                status = 'CONFLICTING_REVIEW_SEQUENCES'
            results[status] += 1
            writer.writerow([collection, source_label, label, record['count'], status, rendered, canonical(record['statuses']), canonical(record['mappings']), canonical(record['materials'])])
    return {'partitions': dict(partitions), 'material_counts': dict(material_counts), 'train_label_groups': len(groups), 'mapping_status_counts': dict(results), 'heldout_rows_linked': 0}


def build(base, foundation, manifest, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    inputs = {name: foundation / name for name in ('unicode-sign-candidates.csv', 'translation-key-candidates.json', 'summary.json')}
    inputs['modern_manifest'] = manifest
    hashes = {name: digest(path) for name, path in inputs.items()}
    foundation_summary = json.loads(inputs['summary.json'].read_text())
    if foundation_summary['unicode_version'] != '17.0.0' or foundation_summary['status'] != 'LINGUISTIC_FOUNDATION_CANDIDATES_COMPLETE':
        raise ValueError('Unexpected linguistic foundation version or status')
    staging = Path(tempfile.mkdtemp(prefix=output.name + '.tmp-', dir=output.parent))
    db_path = staging / 'knowledge-graph.sqlite3'
    try:
        with closing(sqlite3.connect(base.as_uri() + '?mode=ro', uri=True)) as src, closing(sqlite3.connect(db_path)) as db:
            src.backup(db)
            db.execute('PRAGMA foreign_keys=ON')
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)] or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('Base graph integrity or foreign key check failed')
            for table, columns in [('node', ['id', 'kind', 'properties']), ('edge', ['id', 'source', 'relation', 'target', 'properties'])]:
                if [row[1] for row in db.execute(f'PRAGMA table_info({table})')] != columns:
                    raise ValueError(f'Unexpected base graph schema: {table}')
            original_nodes = db.execute('SELECT COUNT(*) FROM node').fetchone()[0]
            original_edges = db.execute('SELECT COUNT(*) FROM edge').fetchone()[0]
            base_snapshot_sha256 = digest(db_path)
            graph = Graph(db)
            with db:
                source = graph.source(foundation_summary['source_url'], 'unicode_property_catalogue', version='17.0.0', input_sha256=foundation_summary['input_sha256'], candidate_csv_sha256=hashes['unicode-sign-candidates.csv'])
                chars, scripts = add_unicode(graph, inputs['unicode-sign-candidates.csv'], source)
                print(f'Unicode candidates staged: {len(chars):,}', flush=True)
                if len(chars) != foundation_summary['character_candidates']:
                    raise ValueError('Unicode catalogue count disagrees with summary')
                translation_count = add_translation(graph, inputs['translation-key-candidates.json'], scripts)
                if translation_count != foundation_summary['translation_key_candidates']:
                    raise ValueError('Translation catalogue count disagrees with summary')
                modern = add_modern(graph, manifest, chars, hashes['modern_manifest'], staging / 'modern-label-crosswalk.csv')
                if any(digest(path) != hashes[name] for name, path in inputs.items()):
                    raise ValueError('Input changed during build')
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)] or db.execute('PRAGMA foreign_key_check').fetchone():
                raise ValueError('Staged graph integrity or foreign key check failed')
            final_nodes = db.execute('SELECT COUNT(*) FROM node').fetchone()[0]
            final_edges = db.execute('SELECT COUNT(*) FROM edge').fetchone()[0]
            if final_nodes != original_nodes + sum(graph.nodes.values()) or final_edges != original_edges + sum(graph.edges.values()):
                raise ValueError('Unexpected graph count change')
            summary = {'status': 'LINGUISTIC_GRAPH_CANDIDATE_SNAPSHOT_COMPLETE', 'base_graph': str(base), 'base_snapshot_sha256': base_snapshot_sha256, 'input_sha256': hashes, 'implementation_sha256': digest(Path(__file__)), 'base_nodes': original_nodes, 'base_edges': original_edges, 'added_node_types': dict(graph.nodes), 'added_relationship_types': dict(graph.edges), 'total_nodes': final_nodes, 'total_edges': final_edges, 'modern_release': modern, 'training_approved': False, 'limitations': ['Staging snapshot only; no canonical identity reconciliation with the application database or PostgreSQL import.', 'Existing research graph includes evaluation evidence; do not use this snapshot as a training graph.', 'Modern mapping uses training rows only and is a candidate assertion, not independently validated identity.', 'No inferred language assignments from Unicode; no invented translations, sign equivalence, or material values.', 'Translation catalogue records only; no images or alignments acquired.']}
        summary['output_database_sha256'] = digest(db_path)
        (staging / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        staging.rename(output)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description='Build an additive linguistic candidate graph snapshot; never mutate the base graph')
    parser.add_argument('--graph', type=Path, required=True)
    parser.add_argument('--foundation', type=Path, required=True)
    parser.add_argument('--modern-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.graph.resolve(strict=True), args.foundation.resolve(strict=True), args.modern_manifest.resolve(strict=True), args.output.resolve())


if __name__ == '__main__':
    main()
