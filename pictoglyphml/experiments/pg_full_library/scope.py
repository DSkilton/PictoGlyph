"""Bind the historical ledger and local, per-source research decisions to one immutable run."""
import csv
import re
from pathlib import Path

from ..pg_extended_research.common import sha, verify, csv_write
from ..pg_image_library.intake import _plain, _read
from ..pg_spatial_research.library import HINT, records, relative

RESERVED = re.compile(r"(?:^|[/_. -])(?:eval(?:uation)?|valid|calibration|held[-_ ]?out|test(?:ing)?\d*|val\d*|dev\d*|reserved)(?:$|[/_. -])", re.I)
TRAIN = re.compile(r"(?:^|[/_. -])train(?:ing)?(?:$|[/_. -])", re.I)
DEDICATED = re.compile(r"(?:^|/)(?:classical-hiragana|devanagari-uci|corpus-litterarum|omniglot(?:-background)?|catmus-(?:modern|medieval)|maya-twkm-huggingface)(?:/|$)", re.I)
BENCHMARK = re.compile(r"(?:^|/)(?:mmm-hieroglyphs|egyptian-mmm)(?:/|$)", re.I)
FIELDS = ("path", "action", "evidence", "review_required")
DENIED = {"DENY", "DENIED", "PROHIBITED", "REJECTED", "REVOKED", "BLOCKED"}


def ledger(library):
    source = _read(library / "configuration.json").get("source_review")
    rows = {}
    if source:
        file, digest = source
        verify(_plain(Path(file)), digest)
        for row in records(file):
            name = row["path"]
            if name in rows or not relative(name):
                raise ValueError("Invalid source review path")
            decisions = {str(row.get(k, "")).strip().upper() for k in
                         ("status", "decision", "rights_decision", "training_approved", "inference_approved")}
            allowed = all(str(row.get(k, "")).strip().lower() == "true" for k in ("training_approved", "inference_approved"))
            state = "DENIED" if decisions & DENIED else ("APPROVED" if allowed else "PENDING")
            rows[name] = dict(state=state, review_required=row.get("review_required", ""))
    from .bullinger import LINES, PAGES, WR
    if LINES in rows:
        for path in (PAGES, WR):
            rows.setdefault(path, dict(state="PENDING", review_required="Separate local scope and publisher partitions required"))
    return rows


def template(library, destination):
    rows = ledger(library)
    csv_write(destination, [dict(path=k, action="HOLD", evidence="", review_required=v["review_required"])
                            for k, v in rows.items() if v["state"] == "PENDING"], FIELDS)
    print(f"Review pending paths in {destination}. Leave unresolved sources on HOLD.")


def review(library, decisions):
    rows = ledger(library)
    settings = {}
    if decisions:
        with _plain(decisions).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                path = row["path"]
                action = row["action"].strip()
                if not relative(path) or path in settings or action not in {"HOLD", "LOCAL_TRAIN_AND_SCORE"}:
                    raise ValueError("Use one HOLD or LOCAL_TRAIN_AND_SCORE per source path")
                if action != "HOLD" and (not row["evidence"].strip() or rows.get(path, {}).get("state") != "PENDING"):
                    raise ValueError("A new local scope needs a pending ledger entry and evidence")
                settings[path] = dict(action=action, evidence=row["evidence"].strip())
    return dict(ledger=rows, decisions=settings, sha256=sha(decisions) if decisions else None)


class Gate:
    def __init__(self, scope, bullinger):
        self.bullinger = bullinger
        self.skip = {}
        for name, row in scope["ledger"].items():
            if row["state"] != "APPROVED":
                self.skip[name] = "SOURCE_" + row["state"]
        for name, decision in scope["decisions"].items():
            if decision["action"] == "HOLD":
                self.skip[name] = "LOCAL_HOLD"
            elif self.skip.get(name) == "SOURCE_PENDING":
                del self.skip[name]

    def __call__(self, collection, path, member, digest):
        name = path + "/" + member
        if HINT.search(name) or RESERVED.search(name):
            return "HOLDOUT"
        if DEDICATED.search(path) or DEDICATED.search(collection):
            return "DEDICATED_SPLIT_ONLY"
        if BENCHMARK.search(path) or BENCHMARK.search(collection):
            return "RESERVED_BENCHMARK"
        if path in self.skip or collection in self.skip:
            return self.skip.get(path) or self.skip[collection]
        if "mdiw13" in path.lower() and not TRAIN.search(member):
            return "NO_EXPLICIT_TRAIN_PATH"
        return self.bullinger(collection, path, member, digest)
