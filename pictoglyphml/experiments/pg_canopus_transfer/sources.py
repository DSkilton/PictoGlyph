"""Acquire the two training-distribution files containing the held-out Canopus texts."""

import csv
import hashlib
import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from ..pg_rosetta_research import corpus, signs, study

BASE = Path(__file__).parent
HF = "https://huggingface.co/datasets/"
FILES = {
    "demotic.jsonl": (HF + "thesaurus-linguae-aegyptiae/tla-demotic-v18-premium/resolve/c02baaaddaf0e2b6b9d128874df23c655eedfe7c/train.jsonl",
                      7284199, "787e9ce8b5005a056f4579723ccffeaa5db1ed0bd7f42b7e5d5ec34d6867a63f"),
    "greek.parquet": (HF + "GBaker/I.PHI/resolve/b4eb6400477de9ec3772bbc55b3b8ebcc2c4610a/data/train-00000-of-00001.parquet",
                      24148864, "75bf5c4ceb1a1976e5d3bed5b721eacc4203ba1b46867caf804f99eef2a1f3bd"),
}
WITNESSES = {"kom": 218981, "tanis": 218656}


@dataclass(frozen=True)
class Clause:
    key: str
    topic: str
    demotic: tuple[str, ...]
    greek: dict
    evidence: dict


def rosetta(folder):
    folder = Path(folder)
    summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    if (summary.get("status") != "COMPLETED_DEVELOPMENT" or summary.get("reserved_test_evaluated") is not False
            or summary["inputs"]["revision"] != corpus.REVISION or summary["inputs"]["xml_sha256"] != corpus.XML_SHA256
            or summary["inputs"]["tei_sha256"] != signs.SHA256):
        raise ValueError("Expected completed P27–P30 with the original editions")
    _, primary, _ = corpus.load(folder/"ugarit.zip")
    return primary, signs.load(folder/"berlin.xml")


def verify(path, size, checksum):
    if path.stat().st_size != size or study.digest(path) != checksum:
        raise ValueError(f"Changed or truncated source {path}")


def acquire(folder, name, offline):
    url, size, checksum = FILES[name]
    path = folder/name
    if path.exists() or offline:
        verify(path, size, checksum)
        return path
    print(f"Fetching {name} · {size/2**20:.1f} MiB", flush=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                body = response.read(size+1)
            if len(body) != size or hashlib.sha256(body).hexdigest() != checksum:
                raise ValueError(f"Unexpected download for {name}")
            temp = folder/f".{name}.{os.getpid()}.part"
            with temp.open("xb") as f:
                f.write(body)
            try:
                os.link(temp, path)
            except FileExistsError:
                verify(path, size, checksum)
            finally:
                temp.unlink()
            return path
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def read_table(name):
    with (BASE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(folder, offline):
    import pyarrow.parquet as pq

    if not offline:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    paths = {name: acquire(folder, name, offline) for name in FILES}
    spec = read_table("passages.csv")
    wanted = {int(row["tla_row"]) for row in spec}
    if len(wanted) != len(spec) or len({r["id"] for r in spec}) != len(spec) or len(spec) != 40:
        raise ValueError("Expected 40 unique passage associations")
    with paths["demotic.jsonl"].open(encoding="utf-8") as f:
        demotic = {i: json.loads(line) for i, line in enumerate(f) if i in wanted}
    rows = pq.read_table(paths["greek.parquet"], columns=["id", "text", "metadata"],
                         filters=[("id", "in", list(WITNESSES.values()))]).to_pylist()
    if len(rows) != 2 or {r["id"] for r in rows} != set(WITNESSES.values()):
        raise ValueError("Missing or duplicate Greek witness")
    greek = {r["id"]: r["text"].split() for r in rows}
    used = {w: set() for w in WITNESSES}
    result = []
    for row in spec:
        d = demotic[int(row["tla_row"])]
        if (d["dateNotBefore"], d["dateNotAfter"]) != ("-250", "-226"):
            raise ValueError("Demotic date band mismatch")
        spans = {}
        for w, key in WITNESSES.items():
            if w == "tanis" and not row["tanis_start"] and not row["tanis_end"]:
                continue
            start, stop = int(row[w+"_start"]), int(row[w+"_end"])
            if not 0 <= start < stop <= len(greek[key]) or used[w].intersection(range(start, stop)):
                raise ValueError(f"Invalid or overlapping {w} passage")
            used[w].update(range(start, stop))
            spans[w] = tuple(greek[key][start:stop])
        result.append(Clause(row["id"], row["topic"], tuple(d["transliteration"].split()), spans, row))
    return result, {r["id"]: r["metadata"] for r in rows}
