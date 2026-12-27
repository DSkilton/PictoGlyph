"""Conservative ordered extracts. Each yield is (parent, runs, fixed publisher partition or None)."""
import json
import re
import unicodedata
from collections import defaultdict
from zipfile import ZipFile


def _segments(items):
    tokens = []
    for token in items:
        if token:
            tokens.append(token)
        elif tokens:
            yield tokens
            tokens = []
    if tokens:
        yield tokens


def coptic(train, dev):
    for path, split in ((train, "train"), (dev, "validation")):
        documents = defaultdict(list)
        current = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# newdoc id = "):
                current = line.partition(" = ")[2].strip()
                if current.startswith("sahidica."):
                    current = None
            elif current and line.startswith("# text = "):
                letters = unicodedata.normalize("NFD", line.partition(" = ")[2].lower())
                documents[current].extend(_segments(
                    ch if "COPTIC" in unicodedata.name(ch, "") and ch.isalpha() else None
                    for ch in letters if unicodedata.category(ch) != "Mn"))
        for doc, runs in documents.items():
            yield doc, runs, split


def linear_b(path):
    for row in json.loads(path.read_bytes())["documents"]:
        runs = []
        for line in (row["content"] or "").splitlines():
            for word in line.split():
                if "-" not in word:
                    continue
                parts = word.split("-")
                if all(re.fullmatch(r"(?:[djkmnpqrstwz]?[aeiou]|dwe|dwo|two|twe|nwa|pte|au|a2|a3|pu2|ra2|ra3|ro2|ta2)", part)
                       for part in parts):
                    runs.append(parts)
        if runs:
            yield str(row["trismegistos"]), runs, None


def linear_a(path):
    records = defaultdict(list)
    for row in json.loads(path.read_bytes())["documents"]:
        label = row["id"].replace("<", "").replace(">", "")
        parent = re.match(r"^([^0-9]+[0-9]+)", label)
        if not parent:
            raise ValueError("Unrecognised SigLA shelfmark")
        items = (f'{a["series"]}{a["number"]}' if a["kind"] != "blank" and a["series"] in {"A", "AB"}
                 and isinstance(a["number"], int) else None for a in row["attestations"])
        records[parent[1]].extend(_segments(items))
    for parent, runs in records.items():
        if runs:
            yield parent, runs, None


def indus(path):
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not re.fullmatch(r"[^/]+/corpus/[^/]+/m[0-9]+\.json", name):
                continue
            sequences = []
            for side in json.loads(z.read(name)):
                last = None
                tokens = []
                for item in side["graphemes"]:
                    damage, line, uncertainty = item["features"][:3]
                    if last != line:
                        tokens.append(None)
                    last = line
                    sign = item["id"]
                    if damage or uncertainty or sign == "P000" or not re.fullmatch("P[0-9]{3}", sign):
                        sign = None
                    tokens.append(sign)
                sequences.extend(_segments(tokens))
            if sequences:
                yield name.split("/")[-1].split(".")[0], sequences, None
