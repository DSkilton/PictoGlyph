from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

FIELDS = ('material', 'representation', 'region', 'period', 'date_start', 'date_end')
MISSING = {'', 'unknown', 'uncertain', 'none', 'null', 'n/a', 'not recorded'}
DECISIONS = ('confirm_publisher_label', 'propose_correction', 'ambiguous', 'segmentation_issue')
SCHEMA = '''
CREATE TABLE node (id TEXT PRIMARY KEY, kind TEXT NOT NULL, properties TEXT NOT NULL);
CREATE TABLE edge (id TEXT PRIMARY KEY, source TEXT NOT NULL REFERENCES node(id), relation TEXT NOT NULL, target TEXT NOT NULL REFERENCES node(id), properties TEXT NOT NULL);
CREATE INDEX edge_source ON edge(source,relation);
CREATE INDEX edge_target ON edge(target,relation);
CREATE INDEX node_kind ON node(kind);
'''


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def key(kind, *parts):
    return kind + ':' + hashlib.sha256(canonical(parts).encode()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream)


def json_file(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def value(record, field):
    result = (record.get(field) or '').strip()
    return '' if result.casefold() in MISSING else result


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Graph:
    def __init__(self, db):
        self.db = db
        self.db.execute('PRAGMA foreign_keys=ON')

    def insert(self, table, identifier, fields):
        result = self.db.execute(f'INSERT INTO {table} VALUES ({",".join("?" for _ in range(len(fields)+1))}) ON CONFLICT(id) DO NOTHING', (identifier, *fields))
        if result.rowcount == 0:
            require(self.db.execute(f'SELECT * FROM {table} WHERE id=?', (identifier,)).fetchone() == (identifier, *fields), f'Conflicting graph identity: {identifier}')
        return identifier

    def node(self, kind, identity, **properties):
        return self.insert('node', key(kind, *identity), (kind, canonical(properties)))

    def edge(self, source, relation, target, **properties):
        payload = canonical(properties)
        return self.insert('edge', key('edge', source, relation, target, payload), (source, relation, target, payload))


class EvidenceGraph:
    def __init__(self, graph, manifest, context, report_dir, ablation=None):
        self.graph, self.manifest, self.context, self.report_dir = graph, manifest, context, report_dir
        self.paths = {'manifest': manifest, 'context': context, **{name: report_dir/name for name in ('report.json', 'validation-sample.csv', 'gate-predictions.csv', 'gate-routing.csv', 'damage-context-ranks.csv')}}
        self.ablation = ablation
        if ablation is not None:
            self.paths.update({'ablation-report.json': ablation/'report.json', 'subset-comparison.csv': ablation/'subset-comparison.csv'})
        self.hashes = {name: digest(path) for name, path in self.paths.items()}
        self.report = json_file(report_dir/'report.json')
        require(self.report['status'] == 'COMPLETE' and self.report['test_evaluated'] is False, 'Completed development-only report required')
        self.release = self.hashes['manifest']
        require(self.report['context_sha256'] == self.hashes['context'] and self.report['sample_sha256'] == self.hashes['validation-sample.csv'], 'Report input hash mismatch')
        require(self.report['experts'] and all(e['release_sha256'] == self.release for e in self.report['experts']), 'Report release mismatch')
        self.experts = {e['job_id']: e for e in self.report['experts']}
        require(len(self.experts) == len(self.report['experts']), 'Duplicate experts')
        self.fractions = tuple(float(f) for f in self.report['fractions'])
        require(self.fractions and self.fractions[0] == 0 and tuple(sorted(set(self.fractions))) == self.fractions and self.fractions[-1] <= 1, 'Invalid damage levels')
        self.records, self.documents, self.labels, self.observations, self.variants = {}, {}, {}, {}, {}
        self.sample = {}
        self.model_nodes = {}

    def load_inputs(self):
        groups = defaultdict(set)
        for record in rows(self.manifest):
            if record['partition'] == 'test':
                continue
            require(record['partition'] in ('train', 'validation') and record['id'] not in self.records, 'Unexpected manifest partition or duplicate ID')
            self.records[record['id']] = record
            groups[record['group']].add(record['partition'])
        require(all(len(p) == 1 for p in groups.values()), 'Document leakage')
        self.groups = {g: next(iter(p)) for g, p in groups.items()}
        for record in rows(self.paths['validation-sample.csv']):
            identifier = record['id']
            require(identifier not in self.sample and identifier in self.records and record == self.records[identifier] and record['partition'] == 'validation', 'Sample not identical to frozen validation manifest')
            self.sample[identifier] = record
        require(len(self.sample) == self.report['sample_count'] and self.sample, 'Sample count mismatch')
        self.contexts, seen = {}, set()
        for record in rows(self.context):
            identifier = record['id']
            require(identifier in self.records and identifier not in seen and record['sha256'] == self.records[identifier]['sha256'], 'Invalid context identity or partition')
            seen.add(identifier)
            require(value(record, 'reviewer') and value(record, 'evidence'), 'Context requires human reviewer and source evidence')
            group = self.records[identifier]['group']
            context = {f: value(record, f) for f in (*FIELDS, 'reviewer', 'evidence')}
            require(group not in self.contexts or context == self.contexts[group], 'Conflicting document-level contextual assertions')
            self.contexts[group] = context
        require(self.contexts, 'Missing reviewed context')

    def label(self, label):
        if label not in self.labels:
            self.labels[label] = self.graph.node('PublisherLabel', (self.release, label), label=label, release_sha256=self.release, canonical_identity_verified=False)
        return self.labels[label]

    def document(self, group):
        if group not in self.documents:
            self.documents[group] = self.graph.node('Manuscript', (self.release, group), group=group, partition=self.groups[group], release_sha256=self.release)
        return self.documents[group]

    def observation(self, identifier):
        if identifier not in self.observations:
            record = self.records[identifier]
            node = self.graph.node('ObservationReference', (self.release, identifier), record_id=identifier, release_sha256=self.release, crop_sha256=record['sha256'], partition=record['partition'], source_url=record.get('source_url', ''), source_member=record.get('source_member', ''), licence=record.get('licence', ''), image_path=record.get('image_path', ''), database_identity_verified=False)
            self.observations[identifier] = node
            self.graph.edge(node, 'OCCURS_IN', self.document(record['group']))
            self.graph.edge(node, 'HAS_PUBLISHER_LABEL', self.label(record['label']), authority='publisher', frozen=True)
            self.graph.edge(node, 'FROM_RELEASE', self.release_node)
        return self.observations[identifier]

    def variant(self, identifier, fraction):
        require(identifier in self.sample and fraction in self.fractions, 'Unknown validation damage variant')
        identity = (identifier, fraction)
        if identity not in self.variants:
            node = self.graph.node('EvaluationVariant', (self.run_node, identifier, fraction), record_id=identifier, fraction=fraction, synthetic_damage=True, seed=self.report['seed'])
            self.graph.edge(node, 'DERIVED_FROM', self.observation(identifier))
            self.graph.edge(node, 'EVALUATED_IN', self.run_node)
            self.variants[identity] = node
        return self.variants[identity]

    def build(self):
        self.load_inputs()
        g = self.graph
        self.release_node = g.node('FrozenRelease', (self.release,), sha256=self.release, scope='development-only graph')
        self.run_node = g.node('EvaluationRun', (self.hashes['report.json'], self.hashes['gate-predictions.csv'], self.hashes['gate-routing.csv'], self.hashes['damage-context-ranks.csv']), report_sha256=self.hashes['report.json'], source_hashes={k: v for k, v in self.hashes.items() if k not in ('ablation-report.json', 'subset-comparison.csv')}, protocol=self.report.get('protocol', ''), test_evaluated=False)
        g.edge(self.run_node, 'EVALUATES_RELEASE', self.release_node)
        counts = Counter((r['group'], r['label']) for r in self.records.values() if r['partition'] == 'train')
        for group in sorted(self.groups):
            doc = self.document(group)
            ctx = self.contexts.get(group)
            if ctx:
                source = g.node('ContextEvidence', (self.hashes['context'], ctx['evidence']), text=ctx['evidence'], context_sha256=self.hashes['context'])
                for field in FIELDS:
                    if ctx[field]:
                        assertion = g.node('MetadataAssertion', (self.release, group, field, ctx[field], source, ctx['reviewer']), field=field, value=ctx[field], reviewer=ctx['reviewer'], status='reviewed_catalogue_assertion', temporal_scope='catalogue edition or documented era' if field.startswith('date_') else None)
                        g.edge(doc, 'HAS_ASSERTION', assertion)
                        g.edge(assertion, 'SUPPORTED_BY', source)
        for (group, label), count in counts.items():
            g.edge(self.document(group), 'TRAIN_LABEL_FREQUENCY', self.label(label), count=count, partition='train')
        for name, expert in self.experts.items():
            node = g.node('FrozenExpert', (name, expert['checkpoint_sha256'], self.release), **expert)
            self.model_nodes[name] = node
            g.edge(self.run_node, 'USES_EXPERT', node)
        self.model_nodes['metadata_prior'] = g.node('MetadataPrior', (self.run_node,), description='Context-weighted training label frequency; not a neural model')
        g.edge(self.run_node, 'USES_EXPERT', self.model_nodes['metadata_prior'])
        for suite in ('visual', 'with_metadata'):
            gate = g.node('GatingEvaluation', (self.run_node, suite), suite=suite, fitting='leave-one-validation-document-out', independent_test=False)
            self.model_nodes[suite] = gate
            g.edge(self.run_node, 'USES_GATE', gate)
        routes = self.load_routes()
        seen = set()
        for record in rows(self.paths['gate-predictions.csv']):
            suite, method = record['suite'], record['method']
            if not (method == 'soft_gate' or (suite == 'visual' and method in self.experts) or (suite == 'with_metadata' and method == 'metadata_prior')):
                continue
            identifier, fraction = record['id'], float(record['fraction'])
            self.check_sample(record)
            require(suite in ('visual', 'with_metadata') and record['predicted'] in self.labels, 'Unknown suite or prediction label')
            identity = (suite, method, identifier, fraction)
            require(identity not in seen, 'Duplicate prediction')
            seen.add(identity)
            correct = record['correct'].casefold()
            require(correct in ('true', 'false') and (correct == 'true') == (record['label'] == record['predicted']), 'Prediction correctness mismatch')
            model = self.model_nodes[suite if method == 'soft_gate' else method]
            prediction = g.node('Prediction', (self.run_node, *identity), suite=suite, method=method, agrees_with_publisher=correct == 'true', out_of_fold_gate=method == 'soft_gate')
            g.edge(self.variant(identifier, fraction), 'HAS_PREDICTION', prediction)
            g.edge(prediction, 'PREDICTED_AS', self.label(record['predicted']))
            g.edge(prediction, 'PRODUCED_BY', model)
            if method == 'soft_gate':
                for expert, weight in routes[(suite, identifier, fraction)].items():
                    g.edge(prediction, 'WEIGHTED_EXPERT', self.model_nodes[expert], weight=weight, causal_attribution=False)
        expected = len(self.sample)*len(self.fractions)*(len(self.experts)+3)
        require(len(seen) == expected, f'Incomplete prediction evidence: {len(seen)} != {expected}')
        nearest_seen = set()
        reference_count = sum(counts.values())
        for record in rows(self.paths['damage-context-ranks.csv']):
            if record['mode'] not in ('visual', 'context'):
                continue
            identifier, fraction, mode = record['id'], float(record['fraction']), record['mode']
            self.check_sample(record)
            identity = (identifier, fraction, mode)
            nearest = record['nearest_id']
            rank = int(record['rank'])
            require(identity not in nearest_seen and nearest in self.records and self.records[nearest]['partition'] == 'train' and 1 <= rank <= reference_count, 'Invalid retrieval evidence')
            nearest_seen.add(identity)
            g.edge(self.variant(identifier, fraction), 'NEAREST_TRAIN_REFERENCE', self.observation(nearest), mode=mode, first_correct_label_rank=rank, run_id=self.run_node)
        require(len(nearest_seen) == len(self.sample)*len(self.fractions)*2, 'Incomplete retrieval evidence')
        if self.ablation is not None:
            self.import_ablation()
        require(all(digest(p) == self.hashes[n] for n, p in self.paths.items()), 'Source evidence changed during graph build')
        return {'status': 'COMPLETE', 'test_evaluated': False, 'release_sha256': self.release, 'source_hashes': self.hashes, 'sample_count': len(self.sample), 'manuscripts': len(self.groups), 'nodes': dict(g.db.execute('SELECT kind,count(*) FROM node GROUP BY kind')), 'edges': dict(g.db.execute('SELECT relation,count(*) FROM edge GROUP BY relation')), 'limitations': ['Research graph; observation references are not mapped to production database IDs.', 'Publisher labels are not independent expert confirmations.', 'Report CSV hashes are recorded at import, not originally signed.', 'Gate weights are not causal explanations. Validation review cannot be used to retrain this evaluation.']}

    def import_ablation(self):
        report = json_file(self.paths['ablation-report.json'])
        require(report['status'] == 'COMPLETE' and report['test_evaluated'] is False and report['context_sha256'] == self.hashes['context'] and report['seed'] == self.report['seed'] and report['fractions'] == list(self.fractions) and report['samples'] == len(self.sample) and report['per_class'] == self.report['per_class'], 'Ablation protocol mismatch')
        require(report['names'] == [*self.experts, 'metadata_prior'] and {e['job_id']: e for e in report['experts']} == self.experts, 'Ablation expert evidence mismatch')
        require(report.get('prior_report') and Path(report['prior_report']).resolve() == self.report_dir.resolve(), 'Ablation must refer to this damage experiment')
        graph = self.graph
        run = graph.node('ExpertAblationRun', (self.hashes['ablation-report.json'], self.hashes['subset-comparison.csv']), report_sha256=self.hashes['ablation-report.json'], comparison_sha256=self.hashes['subset-comparison.csv'], protocol=report.get('protocol', ''), cache_sha256=report['cache_sha256'], combinations=report['combinations'], test_evaluated=False)
        graph.edge(run, 'COMPARES_EXPERTS_FROM', self.run_node)
        subsets, conditions = {}, set()
        for record in rows(self.paths['subset-comparison.csv']):
            subset = record['subset']
            names = subset.split('|')[0].split('+')
            require(len(names) == int(record['expert_count']) and len(set(names)) == len(names) and all(name in report['names'] for name in names), 'Invalid expert subset')
            fraction = float(record['fraction'])
            method = record['method']
            require(fraction in self.fractions and method in ('uniform', 'confidence_router', 'fold_best_fixed', 'soft_gate', 'hard_gate') and (subset, fraction, method) not in conditions, 'Invalid or duplicate subset condition')
            conditions.add((subset, fraction, method))
            if subset not in subsets:
                node = graph.node('ExpertSubset', (run, subset), name=subset, expert_count=len(names), quality_policy=record['quality_policy'])
                subsets[subset] = node
                graph.edge(run, 'EVALUATES_SUBSET', node)
                for name in names:
                    graph.edge(node, 'INCLUDES_EXPERT', self.model_nodes[name])
            metrics = {field: float(record[field]) for field in ('accuracy', 'balanced_accuracy', 'macro_f1', 'val_loss', 'oracle_accuracy')}
            require(all(math.isfinite(v) for v in metrics.values()) and all(0 <= metrics[k] <= 1 for k in ('accuracy', 'balanced_accuracy', 'macro_f1', 'oracle_accuracy')), 'Invalid subset metrics')
            measurement = graph.node('SubsetMeasurement', (run, subset, fraction, method), fraction=fraction, method=method, **metrics)
            graph.edge(subsets[subset], 'HAS_MEASUREMENT', measurement)
        require(len(subsets) == report['combinations']+report['extra_image_only_control'] and len(conditions) == len(subsets)*len(self.fractions)*5, 'Incomplete ablation evidence')

    def check_sample(self, record):
        sample = self.sample.get(record['id'])
        require(sample is not None and all(sample[k] == record[k] for k in ('group', 'label') if k in record), 'Record does not match sample')

    def load_routes(self):
        routes = {}
        for record in rows(self.paths['gate-routing.csv']):
            self.check_sample(record)
            suite, identifier, fraction = record['suite'], record['id'], float(record['fraction'])
            identity = (suite, identifier, fraction)
            require(suite in ('visual', 'with_metadata') and fraction in self.fractions and identity not in routes, 'Invalid route identity')
            experts = list(self.experts) + (['metadata_prior'] if suite == 'with_metadata' else [])
            weights = {name: float(record[f'weight_{name}']) for name in experts}
            require(all(math.isfinite(w) and 0 <= w <= 1 for w in weights.values()) and abs(sum(weights.values())-1) < 1e-5 and record['selected_expert'] in weights and abs(weights[record['selected_expert']]-max(weights.values())) < 1e-6, 'Invalid gate weights')
            routes[identity] = weights
        require(len(routes) == 2*len(self.sample)*len(self.fractions), 'Incomplete routing evidence')
        return routes


def build(manifest, context, report_dir, output, ablation=None):
    output.mkdir(parents=True, exist_ok=False)
    temporary = output/'graph-building.sqlite3'
    with sqlite3.connect(temporary) as db:
        db.executescript(SCHEMA)
        result = EvidenceGraph(Graph(db), manifest, context, report_dir, ablation).build()
        require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'Graph integrity error')
    temporary.rename(output/'knowledge-graph.sqlite3')
    (output/'report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result['nodes'], ensure_ascii=False), flush=True)
    print(f'Knowledge graph: {output}', flush=True)


def review(database, observation, reviewer, decision, evidence, corrected_label=''):
    require(reviewer.strip() and evidence.strip() and decision in DECISIONS and (decision == 'propose_correction') == bool(corrected_label.strip()), 'Reviewer, decision and evidence required; proposed correction requires a label')
    require(database.is_file(), 'Existing graph required')
    with sqlite3.connect(database) as db:
        graph = Graph(db)
        node = db.execute('SELECT properties FROM node WHERE id=? AND kind=?', (observation, 'ObservationReference')).fetchone()
        require(node is not None, 'Unknown observation reference')
        props = json.loads(node[0])
        require(props['partition'] == 'validation', 'This review command is for validation analysis only')
        identifier = graph.node('HumanReview', (str(uuid4()),), reviewer=reviewer, decision=decision, evidence=evidence, proposed_label=corrected_label, recorded_at=datetime.now(timezone.utc).isoformat(), training_eligible=False)
        graph.edge(identifier, 'REVIEWS', observation)
    print(identifier)


def export_postgres(database, output):
    require(database.is_file(), 'Existing graph required')
    schema = 'pictoglyph_research_kg'
    with sqlite3.connect(f'{database.resolve().as_uri()}?mode=ro', uri=True) as db, output.open('x', encoding='utf-8', newline='') as stream:
        db.execute('BEGIN')
        require(not db.execute('PRAGMA foreign_key_check').fetchall(), 'Invalid graph')
        stream.write(f'''BEGIN;
CREATE SCHEMA IF NOT EXISTS {schema};
CREATE TABLE IF NOT EXISTS {schema}.node(id text PRIMARY KEY, kind text NOT NULL, properties jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS {schema}.edge(id text PRIMARY KEY, source text NOT NULL REFERENCES {schema}.node(id), relation text NOT NULL, target text NOT NULL REFERENCES {schema}.node(id), properties jsonb NOT NULL);
CREATE INDEX IF NOT EXISTS kg_source ON {schema}.edge(source,relation);
CREATE INDEX IF NOT EXISTS kg_target ON {schema}.edge(target,relation);
CREATE INDEX IF NOT EXISTS kg_kind ON {schema}.node(kind);
''')
        for table, columns in [('node', 'id,kind,properties'), ('edge', 'id,source,relation,target,properties')]:
            stream.write(f'CREATE TEMP TABLE staging_{table} (LIKE {schema}.{table}) ON COMMIT DROP;\nCOPY staging_{table} ({columns}) FROM STDIN WITH (FORMAT csv);\n')
            writer = csv.writer(stream, lineterminator='\n')
            for row in db.execute(f'SELECT {columns} FROM {table} ORDER BY id'):
                writer.writerow(row)
            stream.write('\\.\n')
            stream.write(f'''INSERT INTO {schema}.{table} ({columns}) SELECT {columns} FROM staging_{table} ON CONFLICT(id) DO NOTHING;
DO $$ BEGIN IF EXISTS (SELECT 1 FROM staging_{table} s JOIN {schema}.{table} t USING(id) WHERE to_jsonb(s) IS DISTINCT FROM to_jsonb(t)) THEN RAISE EXCEPTION 'Graph identity conflict in {table}'; END IF; END $$;
''')
        stream.write('COMMIT;\n')
    print(f'PostgreSQL import script: {output}; live database unchanged')


def main():
    parser = argparse.ArgumentParser(description='Development evidence knowledge graph; does not alter frozen labels or training queue')
    commands = parser.add_subparsers(dest='action', required=True)
    create = commands.add_parser('build')
    for name in ('manifest', 'context', 'report', 'output'):
        create.add_argument('--'+name, type=Path, required=True)
    create.add_argument('--ablation', type=Path)
    export = commands.add_parser('export-postgres')
    export.add_argument('--database', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    feedback = commands.add_parser('review')
    feedback.add_argument('--database', type=Path, required=True)
    for name in ('observation', 'reviewer', 'decision', 'evidence'):
        feedback.add_argument('--'+name, required=True)
    feedback.add_argument('--corrected-label', default='')
    args = parser.parse_args()
    if args.action == 'build':
        build(args.manifest, args.context, args.report, args.output, args.ablation)
    elif args.action == 'export-postgres':
        export_postgres(args.database, args.output)
    else:
        review(args.database, args.observation, args.reviewer, args.decision, args.evidence, args.corrected_label)


if __name__ == '__main__':
    main()
