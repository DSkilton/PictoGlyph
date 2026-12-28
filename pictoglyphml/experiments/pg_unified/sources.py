"""P115. Pool development sequences, retaining source units, gaps and publisher splits."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from ..pg_contextual_research import isicily, lire
from ..pg_cumulative import catalogues as cat
from ..pg_extended_research.common import sha
from ..pg_graph_research import audit, panels, study
from ..pg_rosetta_research import corpus

SICILY = "sicily-greek"
ROSETTA = tuple("rosetta-" + s for s in corpus.STREAMS)
CORE = (*cat.READERS, *ROSETTA, SICILY)


def _file(path):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError(f"Expected an existing local file, without symlinks, at {path}")
    return path


def _ordered(name, row, meta):
    if row.get("ordered") is not True or row["tokens"] != [t for seq in row["sequences"] for t in seq]:
        raise ValueError(f"Unexpected sequence boundaries in {name}")
    return dict(corpus=name, group=row["group"], split=row["split"], sequences=row["sequences"],
                **{f: meta.get(f) for f in panels.FIELDS})


def _signs(base, projection):
    cache = base / "discovery-cache-v1"
    if projection is not None and set(projection) != set(cat.READERS):
        raise ValueError("Unexpected P107 source inventory")
    for name, (reader, _, _, unit) in cat.READERS.items():
        keys, credit = next(p[name] for p in cat.sources.PANELS.values() if name in p)
        paths = [_file(cat.sources.cached(cache, k, True)) for k in keys]
        raw, details = cat.sources.rows_for(name, reader(*paths))
        fields = cat._metadata(name, paths[0], cache)
        rows = [_ordered(name, r, fields.get(r["group"], {})) for r in sorted(raw, key=lambda r: r["group"])]
        if projection is not None:
            projected = [_ordered(name, r, r) for r in projection[name]]
            if projected != rows:
                raise ValueError(f"P107 order, signs, split or metadata disagree with pinned {name}")
            rows = projected
        digests = {k: cat.sources.FILES[k][2] for k in keys}
        yield name, rows, dict(credit=credit, unit=unit, sha256=digests, **details)


def _runs(group):
    original = set(corpus.source_words(group))
    retained = {uid: word for uid, word, _ in corpus.tokens(group, strict=True)}
    segment = []
    for word in group.findall("w"):
        if word in original and word.get("n") in retained:
            segment.append(retained[word.get("n")])
        elif segment:
            yield segment
            segment = []
    if segment:
        yield segment


def _rosetta(archive):
    raw, strict, _ = corpus.load(_file(archive))
    records = {name: [] for name in ROSETTA}
    for xml in corpus.documents(raw).values():
        root = ET.fromstring(xml)
        section = int(root.findtext("title").split()[-1])
        side = "validation" if section % 5 == 0 else "train"
        for s, group in zip(corpus.STREAMS, root.findall(".//wds"), strict=True):
            runs = list(_runs(group))
            expected = [strict.forms[s][t] for t in strict.texts[s].get(section, ())]
            if expected != [w for run in runs for w in run]:
                raise ValueError(f"Unexpected Rosetta source words in {section}")
            if runs:
                name = "rosetta-" + s
                records[name].append(dict(corpus=name, group=f"{name}:section-{section}", split=side,
                                          sequences=runs, **dict.fromkeys(panels.FIELDS)))
    for name, rows in records.items():
        yield name, rows, dict(credit=cat.UG_CREDIT, unit="editorial word form", edition=corpus.STREAMS[name[-1]],
                               xml_sha256=corpus.XML_SHA256, sha256=hashlib.sha256(raw).hexdigest(),
                               partition="Every fifth section held across all versions of the same stone")


def _alias(field, value):
    if not value:
        return None
    family = re.sub(r"[^A-Z]", "", field.upper()).removesuffix("ID")
    family = {"HD": "EDH", "TRISMEGISTOS": "TM"}.get(family, family)
    if family not in {"TM", "EDH", "EDR", "PHI", "EDCS"}:
        return None
    digits = re.sub(r"[^0-9]", "", str(value).split("?")[0]).lstrip("0")
    return (family, digits) if digits else None


def _latin(root):
    path = _file(root / "releases/lire-pilot-v1-approved/sequences.jsonl")
    approval = _file(path.with_name("approval.json"))
    review = _file(path.with_name("review.json"))
    rows = lire.load(path)
    aliases = set()
    for line in lire._verified(path, lire.RELEASE_SHA).splitlines():
        if line.strip():
            fields = json.loads(line).get("candidate_evidence", {}).get("source_aliases", {})
            aliases.update(key for k, v in fields.items() if (key := _alias(k, v)))
    if not aliases:
        raise ValueError("No recognised authority IDs for checking LiRE/I.Sicily overlap")
    info = dict(credit="LiRE · approved local Latin pilot", source=lire.SOURCE, unit="letter",
                sha256=lire.RELEASE_SHA, approval_sha256=sha(approval), review_sha256=sha(review),
                partition="Approved components, train and validation only")
    return rows, aliases, info


def _shared_ids(archive, ids, aliases):
    blocked = set()
    for identity in ids:
        xml = archive.read(f"ISicily-{isicily.REVISION}/inscriptions/{identity}.xml")
        root = ET.fromstring(xml)
        for node in root.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        if any(_alias(*alias) in aliases for alias in isicily._aliases(root) if len(alias) == 2):
            blocked.add(identity)
    return blocked


def _classical(root, extended):
    snapshot = root / "post-submission/contextual-cache" / f"isicily-{isicily.REVISION}.zip"
    corpora, info = isicily.load(_file(snapshot))
    greek = corpora[SICILY]
    if extended:
        latin, aliases, review = _latin(root)
        with ZipFile(snapshot) as archive:
            blocked = _shared_ids(archive, {i for r in greek for i in r["ids"]}, aliases)
        clean = [r for r in greek if blocked.isdisjoint(r["ids"])]
        info["excluded_shared_alias_groups"] = len(greek) - len(clean)
        greek = clean
        yield "lire", [_ordered("lire", r, cat.provenance._classical(r)) for r in latin], review
    info.update(unit="letter", partition="I.Sicily component hash, Greek primary editions only")
    yield SICILY, [_ordered(SICILY, r, cat.provenance._classical(r)) for r in greek], info


def _collect(root, extended, archive, projection=None):
    base = root / "post-submission"
    if not archive:
        raise FileNotFoundError("Missing cached Ugarit archive under post-submission")
    rows, metadata = [], {}
    groups = set()
    for stream in (_signs(base, projection), _rosetta(archive), _classical(root, extended)):
        for name, records, info in stream:
            counts = Counter()
            for row in records:
                side = row["split"]
                if (side not in {"train", "validation"} or not row["group"] or row["group"] in groups
                        or name != row["corpus"] or not row["sequences"] or not all(row["sequences"])):
                    raise ValueError(f"Invalid group, split or sequence in {name}")
                groups.add(row["group"])
                counts[side + "_groups"] += 1
                counts[side + "_units"] += sum(map(len, row["sequences"]))
                counts[side + "_runs"] += len(row["sequences"])
            if not counts["train_groups"] or not counts["validation_groups"] or name in metadata:
                raise ValueError(f"Missing partition or duplicate stream for {name}")
            metadata[name] = dict(info, **counts)
            rows.extend(records)
    if set(metadata) != set(CORE) | ({"lire"} if extended else set()):
        raise ValueError("Incomplete unified training inventory")
    rows.sort(key=lambda r: (r["corpus"], r["group"]))
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return rows, dict(corpora=metadata, extended=extended, rows_sha256=digest, reserved_test_evaluated=False,
                      scope="Local noncommercial development only")


def from_cache(root: Path, extended=False):
    """Offline replay from the original pinned sources when a P99 graph is unavailable."""
    root = Path(root).absolute()
    return _collect(root, extended, cat._archive(root / "post-submission"))


def load(previous: Path, extended=False):
    """Import only the P107 order projection and verify it against the original sources."""
    previous = Path(previous).absolute()
    for name in ("plan.json", "plan.sha256", audit.INDEX, audit.AUDIT):
        _file(previous / name)
    plan = study.read_plan(previous)
    study.check_plan(plan)
    root = Path(plan["root"])
    if previous.parent != root / "post-submission":
        raise ValueError("Unexpected P107 directory")
    archive, stamps = audit.inputs(root, Path(plan["graph"]), previous)
    if stamps != plan["sources"]:
        raise ValueError("P107 sources changed after graph verification")
    projection = panels.load(previous / audit.INDEX, stamps["graph"]["occurrences"])
    rows, manifest = _collect(root, extended, archive, projection)
    manifest.update(graph=stamps["graph"], plan_sha256=sha(previous / "plan.json"))
    return rows, manifest
