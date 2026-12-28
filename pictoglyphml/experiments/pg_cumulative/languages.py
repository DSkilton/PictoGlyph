"""Optional ISO 639-3 reference names. Language codes are not script attributions."""
from collections import defaultdict
from hashlib import sha256
import json
import re

TYPES = {"A":"Ancient","C":"Constructed","E":"Extinct","H":"Historical","L":"Living","S":"Special"}
SOURCE = "ISO 639-3 · Debian iso-codes"


def _validate(raw):
    data = json.loads(raw)
    records = data.get("639-3") if isinstance(data,dict) else None
    if not isinstance(records,list) or not records:
        raise ValueError("Expected ISO 639-3 language records")
    seen = set()
    for record in records:
        if not isinstance(record,dict) or not all(isinstance(record.get(k),str) for k in ("alpha_3","name","type")):
            raise ValueError("Invalid language fields")
        code, name = record["alpha_3"], record["name"]
        if (record["type"] not in TYPES or not re.fullmatch("[a-z]{3}",code) or code in seen
                or not name.strip() or not name.isprintable() or len(name)>200):
            raise ValueError("Duplicate or invalid language reference")
        seen.add(code)
    return records


def ingest(g,path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size>5000000:
        raise ValueError("Expected a regular iso_639-3.json file")
    raw = path.read_bytes()
    records = _validate(raw)
    local = defaultdict(list)
    for uid,label in g.db.execute("SELECT uid,label FROM node WHERE kind='language'"):
        local[label.casefold()].append(uid)
    for record in records:
        code, name, category = record["alpha_3"], record["name"], TYPES[record["type"]]
        group = g.node("iso639:type:"+record["type"],"language class",category,SOURCE)
        uid = g.node("iso639:"+code,"language reference",name,SOURCE,language=name,language_class=category,
                     iso_639_3=code,scope="Reference only",training_approved=False)
        g.edge(uid,"catalogue_category",group,SOURCE)
        for other in local[name.casefold()]:
            g.edge(uid,"same_label",other,SOURCE,scope="Exact label only")
    return dict(count=len(records),sha256=sha256(raw).hexdigest(),credit=SOURCE,
                source="https://salsa.debian.org/iso-codes-team/iso-codes",licence="LGPL-2.1-or-later")
