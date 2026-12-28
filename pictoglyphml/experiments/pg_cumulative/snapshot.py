"""Project a stable PictoGlyph SQLite graph into the read-only cumulative index."""
from collections import defaultdict, deque
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from ..pg_evidence_atlas.sqlite_export import _check, _safe, _stamp
from ..pg_translation_keys.graph import build_graph

SOURCE = "Knowledge graph"
_OFF_LIMITS = re.compile(r"(?:^|[\W_])(?:private|reserved|test|holdout|heldout|held-out|submission)(?:$|[\W_])|[.]ipynb", re.I)
_IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,95}")
_SAFE_ID = re.compile(r"(?:[\w+-]+:)*[\w+-]{1,96}")
_SENSITIVE = re.compile(r"privat|secret|password|passwd|credential|token[_: -]|(?:^|\W)sk-|"
                        r"\.ipynb|submission|notebook|(?:^|[\W_])(?:reserved|test|holdout)(?:$|[\W_])", re.I)
_FACETS = {"script", "language", "site", "region", "place", "period", "date_start", "date_end",
           "material", "representation", "object_type", "genre", "style"}
_PROPERTIES = ("status", "codepoint", "codepoints", "ucd_version", "general_category", "field", "suite", "method",
               "mode", "collection", "authority", "alignment_status", "canonical_mapping_status", "role")
_NUMERIC = ("seed", "count", "weight", "index", "first_correct_label_rank", "train_rows", "fraction",
            "expert_count", "accuracy", "val_loss", "oracle_accuracy", "macro_f1", "balanced_accuracy",
            "queries", "top_1", "top_5", "mrr", "balanced_top_1", "macro_document_top_1", "shortlist_recall")
_BOOLEAN = ("canonical_identity_verified", "database_identity_verified", "not_language_assignment",
            "causal_attribution", "synthetic_damage", "out_of_fold_gate", "agrees_with_publisher")
_PARTITIONS = {"train", "training", "validation", "valid", "dev", "development", "reference", "reference_only"}
_FLAGS = ("reserved", "reserved_test", "reserved_test_evaluated", "test_evaluated", "independent_test",
          "test", "holdout", "private", "is_test", "is_reserved", "is_private")
_TERMS = {"script": "script", "scriptcandidate": "script", "unicodescriptproperty": "script",
          "language": "language", "languagecandidate": "language", "materialcandidate": "material",
          "material": "material", "period": "period", "place": "place", "site": "site", "region": "region"}
_RELATIONS = {"has_assertion": None, "has_reported_language": "language", "in_language": "language",
              "attests_language": "language", "has_language": "language", "has_reported_script": "script",
              "written_in": "script", "uses_script": "script", "has_script": "script",
              "has_unicode_script": "script", "has_reported_material": "material", "has_material": "material",
              "has_period": "period", "has_site": "site", "has_region": "region", "has_place": "place"}
_CHILD = {"has_prediction", "has_assertion", "has_reported_inscription", "has_reported_witness_version",
          "has_version", "has_text", "has_measurement", "has_damage_measurement"}
_PARENT = {"occurs_in", "derived_from", "evaluated_in"}
_SCRIPT = {"Greek": "Greek alphabet", "Coptic": "Coptic alphabet", "Phoenician": "Phoenician alphabet",
           "Mayan": "Maya hieroglyphs", "Maya": "Maya hieroglyphs", "Latin": "Latin alphabet",
           "Egyptian Hieroglyphs": "Egyptian hieroglyphs", "Anatolian Hieroglyphs": "Anatolian hieroglyphs",
           "Syriac": "Syriac script", "Old Persian": "Old Persian cuneiform",
           "Lycian": "Lycian alphabet", "Etruscan": "Etruscan alphabet"}


def _text(value):
    return _safe(value) and value.strip() and not _SENSITIVE.search(value)


def _name(field, value):
    if field == "script":
        name = value.replace("_", " ").strip()
        return _SCRIPT.get(name, name)
    return value.strip()


def _properties(raw):
    if raw == "{}":
        return {}
    if not isinstance(raw, str) or len(raw) > 1_000_000:
        return None
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    obj = {k.casefold():v for k,v in obj.items()}
    if any(k in obj and obj[k] not in (False, 0, "false", "False", "0") for k in _FLAGS):
        return None
    for key in ("partition", "split", "dataset_split"):
        if key in obj and str(obj[key]).strip().casefold() not in _PARTITIONS:
            return None
    if any(_SENSITIVE.search(str(obj[k])) for k in ("scope", "status", "visibility") if k in obj):
        return None
    if any(k in obj and _OFF_LIMITS.search(str(obj[k])) for k in ("record_id","group","label","name")):
        return None
    return obj


def _term(kind, props):
    if kind == "MetadataAssertion":
        field, value = props.get("field"), props.get("value")
        if not isinstance(field, str) or field not in _FACETS:
            return None
    elif kind.casefold() in _TERMS:
        field = _TERMS[kind.casefold()]
        value = props.get("label", props.get("name"))
    else:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if _text(value):
        return field, _name(field, value)
    return None


def _glyph(props):
    code = props.get("codepoint")
    if isinstance(code, str) and re.fullmatch(r"U\+[0-9A-F]{4,6}", code):
        point = int(code[2:], 16)
        if point <= 0x10ffff and chr(point).isprintable() and str(props.get("general_category"))[:1] in ("L","M","N"):
            return chr(point)
    return ""


def _attrs(props, kind=None):
    if not props:
        return {}
    attrs = {k: props[k] for k in _PROPERTIES if _text(props.get(k))}
    attrs.update({k: props[k] for k in _BOOLEAN if type(props.get(k)) is bool})
    metrics = props.get("metrics") if kind == "DamageRetrievalMeasurement" else None
    values = metrics if isinstance(metrics, dict) else props
    for k in _NUMERIC:
        value = values.get(k)
        if (type(value) is int and abs(value) < 2**53) or (type(value) is float and math.isfinite(value)):
            attrs[k] = value
    for key in ("partition", "split", "dataset_split"):
        if key in props:
            attrs["split"] = props[key].strip().casefold()
    if kind:
        if kind == "UnicodeCharacterCandidate" and _glyph(props):
            attrs["glyph"] = _glyph(props)
        for key in _FACETS:
            if _text(props.get(key)):
                attrs[key] = _name(key, props[key])
        if _text(props.get("physical_material")):
            attrs["material"] = props["physical_material"]
        if kind == "ModernPublisherLabelReference":
            for key in ("material", "representation"):
                counts = props.get(key+"_counts")
                if isinstance(counts, dict):
                    values = sorted(k for k,n in counts.items() if _text(k) and type(n) is int and n > 0)
                    if values:
                        attrs[key] = values[0] if len(values) == 1 else values
        if term := _term(kind, props):
            attrs[term[0]] = term[1]
    return attrs


def _label(kind, props, uid):
    if kind == "UnicodeCharacterCandidate" and (glyph := _glyph(props)):
        name = props.get("unicode_name")
        return glyph+" · "+(name if _text(name) else props["codepoint"])
    if kind == "MetadataAssertion":
        if item := _term(kind, props):
            return f"{item[0]} · {item[1]}"
    elif kind not in {"ContextEvidence", "LinguisticSource", "ObservationReference", "EvaluationVariant"}:
        for key in ("label", "name", "unicode_name", "codepoint", "codepoints", "release_label", "group", "method", "suite"):
            if _text(props.get(key)):
                return props[key]
    return f"{kind} · {uid[-10:]}"


def _uid(identifier, kind, props, references):
    if identifier.startswith("pgkeys:"):
        if references.get(identifier) != (kind, props.get("label")):
            raise ValueError("Reference ID does not match its catalogue kind and label")
        return identifier
    if len(identifier) <= 200 and _SAFE_ID.fullmatch(identifier) and _text(identifier):
        return "kg:"+identifier
    return "kg:masked."+hashlib.sha256(identifier.encode()).hexdigest()


def _nodes(db):
    refs = {n["id"]:(n["type"],n["label"]) for n in build_graph()["nodes"]}
    ids, terms, own, parts = {}, {}, {}, {}
    for raw_id, kind, raw in db.execute("SELECT id,kind,properties FROM node"):
        if not isinstance(raw_id,str) or not raw_id or raw_id in ids:
            raise ValueError("Expected unique text node identifiers")
        ids[raw_id] = None
        if (_OFF_LIMITS.search(raw_id) or not isinstance(kind,str) or not _IDENTIFIER.fullmatch(kind) or _SENSITIVE.search(kind)
                or re.search("review|accountuser|contributor",kind,re.I)):
            continue
        props = _properties(raw)
        if props is None:
            continue
        ids[raw_id] = _uid(raw_id,kind,props,refs)
        if term := _term(kind,props):
            terms[raw_id] = term
        if kind.casefold() in ("manuscript", "object", "artefact", "document", "inscription"):
            own[raw_id] = {k:v for k,v in _attrs(props,kind).items() if k in _FACETS}
        for key in ("partition", "split", "dataset_split"):
            if key in props:
                parts[raw_id] = props[key].strip().casefold()
    return ids, terms, own, parts


def _relationships(db, ids, terms, own, parts):
    relations = sorted(_CHILD | _PARENT | _RELATIONS.keys())
    query = "SELECT source,relation,target,properties FROM edge WHERE lower(relation) IN ("+",".join("?"*len(relations))+")"
    children, assertions, membership, versions = defaultdict(list), [], [], []
    for a, relation, b, raw in db.execute(query,relations):
        rel = relation.lower()
        if a not in ids or b not in ids:
            raise ValueError("Knowledge graph has a dangling edge")
        if rel in _CHILD or rel in _PARENT:
            parent, child = (a,b) if rel in _CHILD else (b,a)
            children[parent].append(child)
            if _properties(raw) is None or (parent in parts and child in parts and parts[parent]!=parts[child]):
                ids[child] = None
            if rel == "occurs_in":
                membership.append((a,b))
            if rel in ("has_reported_inscription", "has_reported_witness_version"):
                versions.append((a,b))
        if rel == "has_unicode_script" and a.startswith("linguistic:v1:unicode:"):
            continue
        if rel in _RELATIONS and b in terms and _properties(raw) is not None:
            field, value = terms[b]
            if field == _RELATIONS[rel] or rel=="has_assertion":
                assertions.append((a,b,field,value))

    todo = deque(k for k,v in ids.items() if v is None)
    while todo:
        for child in children.get(todo.popleft(),()):
            if ids.get(child):
                ids[child] = None
                todo.append(child)
    facets = defaultdict(lambda: defaultdict(set))
    for subject, target, field, value in assertions:
        if ids.get(subject) and ids.get(target):
            facets[subject][field].add(value)
    for artefact, version in versions:
        if ids.get(artefact) and ids.get(version):
            for field, values in facets.get(version,{}).items():
                if field in ("language", "script"):
                    facets[artefact][field].update(values)
    for child, parent in membership:
        if ids.get(child) and ids.get(parent):
            for field, value in own.get(parent,{}).items():
                facets[child][field].add(value)
            for field, values in facets.get(parent,{}).items():
                facets[child][field].update(values)
    return facets


def _codepoints(g):
    mapping = defaultdict(list)
    for uid in getattr(g, "ids", ()):
        if uid.startswith("sign:") and re.fullmatch(r"U\+[A-F0-9]{4,6}", uid.split(":")[-1]):
            mapping[uid.split(":")[-1]].append(uid)
    return mapping


def _import(g, db):
    ids, terms, own, parts = _nodes(db)
    facets = _relationships(db,ids,terms,own,parts)
    nodes = edges = skipped = bridges = 0
    encoded = _codepoints(g)
    for key,kind,raw in db.execute("SELECT id,kind,properties FROM node"):
        uid = ids[key]
        if uid is None:
            continue
        props = _properties(raw)
        attrs = _attrs(props, kind)
        for field, values in facets.get(key,{}).items():
            if field in attrs:
                values.update(attrs[field] if isinstance(attrs[field],list) else [attrs[field]])
            attrs[field] = next(iter(values)) if len(values)==1 else sorted(values)
        label = _label(kind,props,uid)
        if kind == "InscriptionCandidate" and all(isinstance(attrs.get(k),str) for k in ("language","script")):
            label = attrs["language"]+" · "+attrs["script"]
        g.node(uid,kind,label,SOURCE,**attrs)
        nodes += 1
        if kind == "UnicodeCharacterCandidate":
            for other in encoded.get(attrs.get("codepoint"), ()):
                g.edge(uid,"same_codepoint",other,SOURCE,status="encoding only")
                bridges += 1
    for a,rel,b,raw in db.execute("SELECT source,relation,target,properties FROM edge"):
        if a not in ids or b not in ids:
            raise ValueError("Knowledge graph has a dangling edge")
        if (not ids[a] or not ids[b] or not isinstance(rel,str) or not _IDENTIFIER.fullmatch(rel)
                or _SENSITIVE.search(rel) or ("review" in rel.lower() and rel != "CANDIDATE_REVIEWED_UNICODE_MAPPING")):
            skipped += 1
            continue
        props = _properties(raw)
        if props is None:
            skipped += 1
            continue
        g.edge(ids[a],rel,ids[b],SOURCE,**_attrs(props))
        edges += 1
    return dict(nodes=nodes, edges=edges, bridges=bridges, skipped_nodes=len(ids)-nodes, skipped_edges=skipped,
                training_approved=False, reserved_test_evaluated=False)


def ingest(g, path: Path):
    """Caller builds a fresh destination and discards it on any error."""
    path = Path(path)
    if path.suffix.casefold()==".ipynb" or {"submission","submission-merged"} & {part.casefold() for part in path.resolve().parts}:
        raise ValueError("Choose a non-submission research snapshot")
    before = _stamp(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            _check(db)
            if db.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' LIMIT 1").fetchone():
                raise ValueError("Use a graph snapshot without triggers")
            counts = _import(g, db)
    except sqlite3.DatabaseError as exc:
        raise ValueError("Could not read this PictoGlyph graph") from exc
    if _stamp(path) != before:
        raise ValueError("Knowledge graph changed during import")
    return dict(sha256=digest,**counts)
