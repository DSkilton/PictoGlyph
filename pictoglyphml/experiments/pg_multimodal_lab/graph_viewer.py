import json
from collections import defaultdict
from pathlib import Path
import re
import sqlite3

from .data import read_rows, verify, write_json


PICTOGLYPH_SCHEMA = {
    "nodes": {"table": "node", "id": "id", "type": "kind", "properties": "properties"},
    "edges": {"table": "edge", "source": "source", "target": "target", "type": "relation", "evidence": "properties"}
}


def cohort_graph(cohort, limit=500):
    nodes, edges = {}, []
    def node(kind, value, details=None):
        key = kind + ":" + value
        nodes.setdefault(key, {"id": key, "label": value, "type": kind, "details": details or {}})
        return key
    def edge(source, target, kind, evidence, status="recorded"):
        edges.append({"source": source, "target": target, "type": kind, "evidence": evidence, "status": status})
    train_limit = min(len(cohort.train), (limit + 1) // 2)
    validation_limit = min(len(cohort.val), limit - train_limit)
    train_limit = min(len(cohort.train), limit - validation_limit)
    for row in cohort.train[:train_limit] + cohort.val[:validation_limit]:
        occurrence = node("occurrence", row["id"], {key: value for key, value in row.items() if key not in ("image_path", "text")})
        for field, kind, relation in (("group", "artefact", "part_of"), ("source", "source", "recorded_by"), ("script", "script", "recorded_script"), ("label", "sign", "catalogue_annotation"), ("language", "language", "recorded_language"), ("region", "region", "recorded_region"), ("material", "material", "recorded_material"), ("style", "style", "recorded_style"), ("sequence_id", "sequence", "occurs_in"), ("parallel_id", "parallel", "attested_parallel"), ("religion", "religion", "recorded_religion"), ("document_type", "document_type", "recorded_document_type")):
            if row.get(field):
                evidence = row.get("parallel_evidence") if field == "parallel_id" else row.get("source_reference") or row.get("source")
                edge(occurrence, node(kind, row[field]), relation, evidence or "Unspecified", "annotation" if field == "label" else "recorded")
        if row.get("date_min") or row.get("date_max"):
            edge(occurrence, node("date", row.get("date_min", "?") + " … " + row.get("date_max", "?")), "recorded_date_range", row.get("source_reference") or row["source"])
    return {"nodes": list(nodes.values()), "edges": edges, "title": "PictoGlyph linked development evidence", "note": f"Bounded development cohort ({min(limit, len(cohort.rows))} of {len(cohort.rows)} occurrences). No test rows. Recorded annotations do not establish historical relationships."}


def sqlite_graph(path, expected, spec, limit, focus=None, search=None, relation=None):
    path = Path(path).resolve(strict=True)
    verify(path, expected)
    if Path(str(path) + "-wal").exists():
        raise ValueError("Use a stable SQLite export without a WAL")
    def identifier(value):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("Invalid SQLite identifier")
        return '"' + value + '"'
    def query(connection, table_spec, fields):
        columns = ", ".join(identifier(table_spec[field]) if table_spec.get(field) else "NULL" for field in fields)
        conditions, params = [], []
        if focus and "source" in fields:
            conditions.append(f"({identifier(table_spec['source'])}=? OR {identifier(table_spec['target'])}=?)")
            params.extend([focus, focus])
        if search and "source" in fields:
            node_spec = spec["nodes"]
            columns_to_search = [identifier(node_spec[key]) for key in ("id", "label", "properties") if node_spec.get(key)]
            clauses = " OR ".join(f"instr(lower(CAST({col} AS TEXT)), lower(?)) > 0" for col in columns_to_search)
            matches = connection.execute(f"SELECT {identifier(node_spec['id'])} FROM {identifier(node_spec['table'])} WHERE {clauses} ORDER BY 1 LIMIT 100", [search]*len(columns_to_search)).fetchall()
            if not matches:
                return []
            placeholders = ",".join("?" for _ in matches)
            conditions.append(f"({identifier(table_spec['source'])} IN ({placeholders}) OR {identifier(table_spec['target'])} IN ({placeholders}))")
            params.extend([m[0] for m in matches]*2)
        if relation and "source" in fields:
            conditions.append(f"{identifier(table_spec['type'])}=?")
            params.append(relation)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        return connection.execute(f"SELECT {columns} FROM {identifier(table_spec['table'])}{where} ORDER BY 1, 2 LIMIT ?", (*params, limit)).fetchall()
    with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
        connection.execute("PRAGMA query_only=ON")
        edge_rows = query(connection, spec["edges"], ("source", "target", "type", "evidence", "status"))
        if not edge_rows:
            raise ValueError("No graph edges matched this snapshot/filter")
        ids = set(str(value) for edge in edge_rows for value in edge[:2])
        node_spec = spec["nodes"]
        columns = ", ".join(identifier(node_spec[f]) if node_spec.get(f) else "NULL" for f in ("id", "label", "type", "properties"))
        nodes = []
        for item in sorted(ids):
            row = connection.execute(f"SELECT {columns} FROM {identifier(node_spec['table'])} WHERE {identifier(node_spec['id'])}=? LIMIT 1", (item,)).fetchone()
            properties = {}
            if row and row[3]:
                try:
                    properties = json.loads(row[3])
                    if not isinstance(properties, dict):
                        properties = {"properties": str(properties)}
                except (ValueError, TypeError):
                    properties = {"properties": str(row[3])}
            label = row[1] if row else None
            label = label or next((str(properties[k]) for k in ("label", "record_id", "group", "value", "name", "description") if properties.get(k)), item[:30])
            nodes.append({"id": item, "label": label, "type": str(row[2] or "unknown") if row else "unknown", "details": {"snapshot": path.name, **properties}})
        edges = [{"source": str(src), "target": str(dst), "type": str(kind or "unspecified"), "evidence": str(evidence or "not exported"), "status": str(status or ("model_candidate" if any(word in str(kind).upper() for word in ("PREDICT", "NEAREST", "WEIGHTED")) else "recorded_relation"))} for src, dst, kind, evidence, status in edge_rows]
    verify(path, expected)
    return {"nodes": nodes, "edges": edges, "title": "PictoGlyph read-only graph snapshot", "note": f"Showing {len(edges)} edges of the explicit local export; may contain reserved annotations. Viewer only, never an experiment input."}


def add_candidates(graph, path, digest, limit=200):
    verify(path, digest)
    ids = {n["id"] for n in graph["nodes"]}
    count = 0
    for row in read_rows(path):
        src = "occurrence:" + row["id"]
        for candidate, score in zip(row["candidates"].split("|"), row.get("scores", "").split("|")):
            dst = "occurrence:" + candidate
            if src in ids and dst in ids and src != dst:
                graph["edges"].append({"source": src, "target": dst, "type": "model_candidate", "evidence": f"{Path(path).name}; similarity={score}", "status": "unreviewed_candidate"})
                count += 1
                if count >= limit:
                    return


def render(graph, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "graph.json", graph)
    payload = json.dumps(graph, ensure_ascii=True).replace("<", "\\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("__GRAPH_PAYLOAD__", payload), encoding="utf-8")
