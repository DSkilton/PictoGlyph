"""Import the fixed Ugarit edition, keeping evaluation links outside all model inputs."""

from __future__ import annotations

import hashlib
import io
import re
import time
import unicodedata
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

REVISION = "fa4c3961c27656b6177f594bd66024313beb6b27"
REPO = "digitalRosettaStoneProject/Ugarit-XML-Files"
URL = f"https://codeload.github.com/{REPO}/zip/{REVISION}"
XML_SHA256 = "399eebc2eabaef065a9034b9bac795858b440a092593f7100f730af6422c0417"
LIMIT = 2_000_000
STREAMS = {"H": "Hieroglyphic Egyptian", "D": "Demotic Egyptian", "G": "Ancient Greek"}
LABELS = ("EGY", "EGY", "GRC")


@dataclass(frozen=True)
class Corpus:
    texts: dict[str, dict[int, tuple[int, ...]]]
    gold: dict[tuple[str, str, int], dict[int, set[int]]]
    forms: dict[str, dict[int, str]]
    audit: dict


def fetch():
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=60) as response:
                if not response.url.startswith("https://codeload.github.com/"):
                    raise ValueError("Unexpected dataset redirect")
                return response.read(LIMIT + 1)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def documents(payload):
    if len(payload) > LIMIT:
        raise ValueError("Archive above size bound")
    digest = hashlib.sha256()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = sorted((item for item in archive.infolist() if item.filename.endswith(".xml")), key=lambda item: item.filename)
        if len(files) != 47 or sum(f.file_size for f in files) > LIMIT:
            raise ValueError("Unexpected XML inventory")
        result = {}
        for f in files:
            name = Path(f.filename).name
            if not re.fullmatch(r"\d{5}\.xml", name) or name in result:
                raise ValueError("Invalid section file")
            result[name] = archive.read(f)
            digest.update(name.encode() + b"\0" + hashlib.sha256(result[name]).digest())
    if digest.hexdigest() != XML_SHA256:
        raise ValueError("Rosetta XML fingerprint mismatch")
    return result


def source_words(group):
    """The first half of the nonempty blocks is ancient, the second half English."""
    blocks = [[]]
    for word in group.findall("w"):
        if word.findtext("text") == "###":
            if blocks[-1]:
                blocks.append([])
        else:
            blocks[-1].append(word)
    blocks = [b for b in blocks if b]
    if len(blocks) == 1:
        if any(any(c.isalpha() for c in w.findtext("text")) for w in blocks[0]):
            raise ValueError("Unrecognised monolingual block")
        return []
    if not blocks or len(blocks) % 2:
        raise ValueError("Unpaired source and translation blocks")
    return [w for b in blocks[:len(blocks)//2] for w in b]


def tokens(group, strict):
    stack = []
    closers = {"]": "[", "}": "{"}
    for word in source_words(group):
        form = unicodedata.normalize("NFC", word.findtext("text").strip())
        if form == "|" and stack == ["["]:
            stack.clear()
        elif form in closers.values():
            stack.append(form)
        elif form in closers:
            opening = closers[form]
            if opening not in stack:
                raise ValueError("Unexpected closing bracket")
            stack.remove(opening)
        elif not form.startswith("|") and any(c.isalpha() for c in form) and (not strict or not stack):
            refs = word.find("refs").get("nrefs").replace("|", " ").split()
            yield word.get("n"), form, set(refs)
    if stack:
        raise ValueError("Unclosed editorial marker")


def parse(xmls, strict=True):
    vocab = {s: {} for s in STREAMS}
    texts = {s: {} for s in STREAMS}
    gold, docs = {}, {}
    for file, xml in sorted(xmls.items()):
        root = ET.fromstring(xml)
        section = int(root.findtext("title").split()[-1])
        identifier = root.findtext("id")
        if section in docs or file != f"{identifier}.xml":
            raise ValueError("Unexpected section ID")
        docs[section] = identifier
        languages = tuple(l.get("{http://www.w3.org/XML/1998/namespace}lang") for l in root.findall(".//language"))
        groups = root.findall(".//wds")
        if languages != LABELS or [w.get("lnum") for w in groups] != ["L1", "L2", "L3"]:
            raise ValueError("Unexpected column layout")
        positions = {}
        for s, group in zip(STREAMS, groups):
            sequence = []
            for uid, form, refs in tokens(group, strict):
                if uid in positions:
                    raise ValueError("Duplicate occurrence identifier")
                positions[uid] = (s, len(sequence), refs)
                sequence.append(vocab[s].setdefault(form, len(vocab[s])))
            if sequence:
                texts[s][section] = tuple(sequence)
        for uid, (s, i, refs) in positions.items():
            for other in refs & positions.keys():
                t, j, back = positions[other]
                if uid not in back or t == s:
                    raise ValueError("Malformed reference link")
                gold.setdefault((s, t, section), {}).setdefault(i, set()).add(j)
    if set(docs) != set(range(1, 48)):
        raise ValueError("Incomplete section set")
    audit = {"sections": len(docs), "section_files": docs, "bracket_filter": strict,
             "streams": {s: {"sections": len(rows), "tokens": sum(map(len, rows.values())),
                             "types": len(vocab[s]), "missing": sorted(docs.keys() - rows.keys())} for s, rows in texts.items()}}
    return Corpus(texts, gold, {s: {idx: word for word, idx in v.items()} for s, v in vocab.items()}, audit)


def load(archive=None):
    if archive is None:
        raw = fetch()
    else:
        with Path(archive).open("rb") as f:
            raw = f.read(LIMIT + 1)
    xmls = documents(raw)
    return raw, parse(xmls), parse(xmls, strict=False)


def joined_texts(archive):
    """Sensitivity to editorial segmentation. Join retained forms separated by a dot."""
    texts = {s: {} for s in STREAMS}
    for xml in documents(archive).values():
        root = ET.fromstring(xml)
        section = int(root.findtext("title").split()[-1])
        for s, group in zip(STREAMS, root.findall(".//wds")):
            retained = {uid: form for uid, form, _ in tokens(group, True)}
            forms, join = [], False
            for word in source_words(group):
                uid = word.get("n")
                if uid in retained:
                    if join and forms:
                        forms[-1] += "." + retained[uid]
                    else:
                        forms.append(retained[uid])
                join = word.findtext("text") == "."
            if forms:
                texts[s][section] = tuple(forms)
    return texts
