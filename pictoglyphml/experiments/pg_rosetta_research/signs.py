"""Blind repetitions in Berlin EpiDoc, with editorial cartouche tags for evaluation only."""

import hashlib
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from .corpus import documents, source_words

URL = "https://osf.io/download/uepv6/"
SHA256 = "30129cf7dc3319f85a056758a090916e8451ec472d76641bb18071a129ed19a1"


def load(path=None):
    for attempt in range(3):
        try:
            with (Path(path).open("rb") if path else urllib.request.urlopen(URL, timeout=45)) as f:
                payload = f.read(200_000)
            if hashlib.sha256(payload).hexdigest() != SHA256:
                raise ValueError("Berlin TEI fingerprint mismatch")
            return payload
        except OSError:
            if path or attempt == 2:
                raise
            time.sleep(2**attempt)


def _walk(element, inside=False):
    marked = inside or element.get("rend") == "cartouche"
    if element.tag.rsplit("}", 1)[-1] in ("gap", "g"):
        yield "|", False
    for char in element.text or "":
        if 0x13000 <= ord(char) < 0x13500:
            yield char, marked
    for child in element:
        yield from _walk(child, marked)
        for char in child.tail or "":
            if 0x13000 <= ord(char) < 0x13500:
                yield char, marked


def decode(payload):
    zone = ET.fromstring(payload).find(".//{*}zone[@n='hieroglyphic_version']")
    lines, truth = {}, {}
    for line in zone.findall("./{*}line"):
        i = int(line.get("n").split("+")[-1])
        chars, labels = zip(*_walk(line))
        lines[i] = "".join(chars)
        truth[i] = labels
    if sorted(lines) != list(range(1, 15)):
        raise ValueError("Expected fourteen hieroglyphic lines")
    return lines, truth


def repeats(lines):
    """Rank exact strings by repeated length across distinct lines, ignoring all markup."""
    matches = defaultdict(list)
    for line, text in lines.items():
        for block in re.finditer(r"[^|]+", text):
            for n in range(4, len(block.group())+1):
                for start in range(block.start(), block.end()-n+1):
                    matches[text[start:start+n]].append((line, start))
    by_lines = {}
    for word, occurrences in matches.items():
        indices = tuple(sorted({i for i, _ in occurrences}))
        if len(indices) >= 3 and len(word) > len(by_lines.get(indices, "")):
            by_lines[indices] = word
    best = [(word, indices, matches[word]) for indices, word in by_lines.items()]
    return sorted(best, key=lambda row: (-(len(row[0])-1)*(len(row[1])-1), row[1]))


def section_map(archive):
    """A section spanning two lines contributes to both coarse windows."""
    raw = {}
    for xml in documents(archive).values():
        root = ET.fromstring(xml)
        section = int(root.findtext("title").split()[-1])
        raw[section] = source_words(root.find(".//wds"))
    mapping = defaultdict(set)
    line = None
    for section in sorted(raw):
        for w in raw[section]:
            form = w.findtext("text")
            if form.startswith("|x+"):
                line = int(form[3:])
            elif any(c.isalpha() for c in form) and line:
                mapping[line].add(section)
    if sorted(mapping) != list(range(1, 15)):
        raise ValueError("Missing line anchors")
    return mapping


def candidate_groups(corpus, mapping, stream, support):
    """List co-occurrence ties. There is no supervised sign-to-word dictionary here."""
    lines = defaultdict(set)
    for i, sections in mapping.items():
        for section in sections:
            for token in corpus.texts[stream].get(section, ()):
                lines[token].add(i)
    scored = defaultdict(list)
    for token, occurrences in lines.items():
        if len(occurrences) < 2:
            continue
        overlap = len(occurrences & support)/len(occurrences | support)
        if overlap:
            scored[overlap].append(corpus.forms[stream][token])
    if not scored:
        return {"overlap": None, "tied": []}
    return {"overlap": max(scored), "tied": sorted(scored[max(scored)])}


def run(payload, archive, corpus):
    lines, truth = decode(payload)
    candidates = repeats(lines)
    mapping = section_map(archive)
    rows = []
    for word, indices, windows in candidates:
        marked = sum(all(truth[i][start:start+len(word)]) for i, start in windows)
        rows.append({"signs": word, "size": len(word), "lines": list(indices),
                     "repeat_score": (len(word)-1)*(len(indices)-1),
                     "occurrences": len(windows), "inside_cartouche": marked,
                     "co_occurrence": {s: candidate_groups(corpus, mapping, s, set(indices)) for s in "HDG"}})
    characters = "".join(lines.values()).replace("|", "")
    return {"unicode_signs": len(characters), "distinct": len(set(characters)), "lines": len(lines),
            "cartouche_signs": sum(sum(flags) for flags in truth.values()),
            "section_map": {i: sorted(ks) for i, ks in mapping.items()}, "patterns": rows}
