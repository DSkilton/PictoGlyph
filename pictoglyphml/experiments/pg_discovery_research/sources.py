"""Checksum-pinned script panels for noncommercial local development only."""
import json
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from ..pg_context_learning.study import cohort, ARMS
from ..pg_extended_research.common import sha, verify
from ..pg_integrated_research.design import describe, fingerprint
from . import catalogues, cuneiform, egypt

UD = "https://raw.githubusercontent.com/UniversalDependencies/UD_Coptic-Scriptorium/bbb6546254a1d34b90952ea4a7173d15b6b2bb5b/"
AEGEAN = "https://github.com/ryanpavlicek/pyaegean/releases/download/"
FILES = {
    "cop-train.conllu": (UD + "cop_scriptorium-ud-train.conllu", 3708988,
                         "aa6fa27ce7e25b9cbb8afaee4a3a9b2c4042d1190d11d54c3ca2483dd4078bac"),
    "cop-dev.conllu": (UD + "cop_scriptorium-ud-dev.conllu", 1082113,
                       "ce55dd58495ac792f7aaf3b2fd32d6037a653d17818f8c6c94533eb7bb26b0ef"),
    "damos-corpus.json": (AEGEAN + "damos-corpus-v2/damos-corpus.json", 3104186,
                          "eab9ccdfc4324b62f015bccd5e3f917f256cab8c058840842127eadecfbca2d2"),
    "sigla-corpus.json": (AEGEAN + "sigla-corpus-v4/sigla-corpus.json", 1335389,
                          "9a5e4783146144fc5ac54c5dc2b372b39cc0e0ea40ca15207243f8c539f03dd8"),
    "cisi.zip": ("https://codeload.github.com/mayig/indus-valley-script-corpus/zip/ad2f1e218a34b8c33c57de0d6cb8d99272765bbb",
                 333380, "4d0bee925b20e1c3e5539517bf30b3adbf397e24fdc130b349b990752367e42c"),
    "saao.zip": (cuneiform.URL, cuneiform.SIZE, cuneiform.SHA256),
    "aes-tombs.json": ("https://raw.githubusercontent.com/simondschweitzer/aes/35276d2527cca1a055e31ed5f6683e777717170f/files/aes/_aes_bbawgrabinschriften.json",
                       47804157, "eb5b4a2e63d3bca7502bd0b3c56ffae8c4e937f3f52e2220a3c30b3f6d36c7db"),
}
PANELS = {
    "P57": {
        "egyptian-tomb-texts": (("aes-tombs.json",), "Ancient Egyptian Sentences · S. D. Schweitzer, BBAW (S. Grunert, A. Burkhardt) · CC BY-SA 4.0 · grouped by text ID, multiple texts per tomb possible"),
        "coptic": (("cop-train.conllu", "cop-dev.conllu"), "UD Coptic Scriptorium · CC BY 4.0 · letters from train and dev, Sahidica omitted"),
        "linear-b": (("damos-corpus.json",), "DĀMOS · F. Aurora, University of Oslo via pyaegean · CC BY-NC-SA 4.0 · syllabograms in intact transcribed words"),
        "cuneiform": (("saao.zip",), "SAAo/SAA01 · S. Parpola & Neo-Assyrian Text Corpus Project, M. Luukko · ORACC mirror · CC BY-SA 3.0"),
    },
    "P58": {
        "linear-a": (("sigla-corpus.json",), "SigLA · E. Salgarella & S. Castellan via pyaegean · CC BY-NC-SA 4.0 · catalogue IDs"),
        "indus": (("cisi.zip",), "CISI · A. Parpola et al., partial digitisation by Michael Carlson (2024) · MIT · catalogue order only"),
    },
}
OPTIONAL = {
    "demotic": "The aligned words and romanised texts do not supply individual Demotic sign IDs",
    "phoenician": "Needs an approved edition with sign order, gaps and parent object IDs",
}


def cached(base, key, offline):
    url, size, digest = FILES[key]
    path = base / key
    if base.is_symlink() or path.is_symlink():
        raise ValueError("Use real cache files")
    if not path.exists():
        if offline:
            raise FileNotFoundError(f"Missing pinned {path}. Prepare a fresh online run")
        print(f"  Fetching {key} ({size:,} bytes)", flush=True)
        base.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            temp = Path(folder) / key
            for attempt in range(3):
                try:
                    with urlopen(Request(url, headers={"User-Agent": "PictoGlyph-research/1.0"}), timeout=90) as response:
                        if not response.url.startswith("https://"):
                            raise ValueError("Insecure source redirect")
                        content = response.read(size + 1)
                    if len(content) != size:
                        raise OSError(f"Unexpected size for {key}")
                    break
                except (URLError, OSError) as exc:
                    if attempt == 2:
                        raise RuntimeError(f"Cannot fetch {key} from {url}. Re-run preflight when online") from exc
                    time.sleep(attempt + 1)
            temp.write_bytes(content)
            verify(temp, digest)
            try:
                path.hardlink_to(temp)
            except FileExistsError:
                pass
    verify(path, digest)
    return path


def rows_for(name, records):
    """Exact duplicate objects get a single vote. Never split a supplied document or reassign a publisher partition."""
    identifiers, copies = set(), {}
    for parent, runs, split in records:
        if not isinstance(parent, str) or not parent.strip() or parent in identifiers or split not in (None, "train", "validation"):
            raise ValueError(f"Missing or reused parent, or invalid partition in {name}")
        identifiers.add(parent)
        if (not isinstance(runs, list) or not runs or any(not isinstance(r, list) or not r for r in runs)
                or any(not isinstance(t, str) or not t.strip() or len(t) > 96 for r in runs for t in r)):
            raise ValueError(f"Expected nonempty ordered sign runs in {name}")
        seq = tuple(t for r in runs for t in r)
        identity = min(seq, seq[::-1]) if name == "indus" else seq
        if identity in copies:
            if copies[identity]["split"] != split:
                raise ValueError(f"Identical transcription across publisher partitions in {name}")
            continue
        copies[identity] = dict(group=name + ":" + parent, split=split, sequences=runs, tokens=list(seq), ordered=True)
    rows = sorted(copies.values(), key=lambda r: fingerprint(["discovery-v1", r["group"]]))
    implicit = sum(r["split"] is None for r in rows)
    if implicit and implicit != len(rows):
        raise ValueError("Never mix publisher and generated partitions")
    if implicit:
        boundary = max(1, round(.2 * len(rows)))
        for i, row in enumerate(rows):
            row["split"] = "validation" if i < boundary else "train"
    if sum(r["split"] == "train" for r in rows) < 2 or not any(r["split"] == "validation" for r in rows):
        raise ValueError(f"Missing development partitions for {name}")
    return rows, dict(input_parents=len(identifiers), duplicate_parents=len(identifiers)-len(rows),
                      partition="group hash 80/20" if implicit else "supplied")


def _local(base, name):
    path = base / (name + ".json")
    checksum = path.with_suffix(".sha256")
    if base.is_symlink() or path.is_symlink() or checksum.is_symlink():
        raise ValueError("No linked inputs")
    if not path.exists() and not checksum.exists():
        return None
    verify(path, checksum.read_text().strip())
    source = json.loads(path.read_bytes())
    if (source["script"] != name or source["unit"] != "sign" or source["approved_local_research"] is not True
            or source["reserved_excluded"] is not True or source["overlap_reviewed"] is not True
            or any(not isinstance(source[k], str) or not source[k].strip() for k in ("source", "licence", "reviewer"))):
        raise ValueError(f"Unreviewed source {name}")
    records = []
    for row in source["objects"]:
        if row["split"] not in ("train", "validation") or row["ordered"] is not True:
            raise ValueError("Require explicit development partitions and source order")
        records.append((row["group"], row["sequences"], row["split"]))
    return records, dict(credit=source["source"] + " · " + source["licence"], sha256=sha(path))


def load(root, phase, public_only, offline):
    readers = {"egyptian-tomb-texts": egypt.load, "coptic": catalogues.coptic, "linear-b": catalogues.linear_b, "linear-a": catalogues.linear_a,
               "indus": catalogues.indus, "cuneiform": cuneiform.load}
    base = root / "post-submission"
    panels, evidence = {}, {}
    for name, (keys, credit) in PANELS[phase].items():
        print(f"Checking {phase} · {name}", flush=True)
        paths = [cached(base / "discovery-cache-v1", key, offline) for key in keys]
        panels[name], counts = rows_for(name, readers[name](*paths))
        evidence[name] = dict(**counts, credit=credit, files={k: dict(url=FILES[k][0], sha256=FILES[k][2]) for k in keys})
    if phase == "P57":
        for name, reason in OPTIONAL.items():
            item = None if public_only else _local(base / "discovery-inputs-v1", name)
            if item is None:
                evidence[name] = dict(credit=reason, status="BLOCKED_DATA")
                panels[name] = None
            else:
                records, details = item
                panels[name], counts = rows_for(name, records)
                evidence[name] = dict(**details, **counts)
    for name, records in panels.items():
        if records is None:
            continue
        groups = {}
        for arm in ARMS:
            train, val = cohort(panels, name, arm)
            groups[arm] = describe(train)
        evidence[name].update(training=groups, validation=describe(val))
        print(f"  {name} · {groups['full']['groups']:,} full training groups · {len(val):,} validation groups", flush=True)
    return panels, evidence


def evaluate(panels, arm, device, stage):
    from . import order
    rows = []
    for name, data in panels.items():
        if data is None:
            rows.append(dict(dataset=name, method="ordered_signs", metric="availability", status="BLOCKED_DATA",
                             n=0, train_n=0, value=None, reason=OPTIONAL[name], eval_sha256=""))
            continue
        print(f"  Evaluating {name} · {arm}", flush=True)
        rows.extend(order.external(name, *cohort(panels, name, arm), device, stage))
    return rows
