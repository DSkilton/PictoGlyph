"""P82. Blind P74 profile transfer to Coptic and Egyptian development panels."""
import json
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..pg_context_learning.study import ARMS, cohort
from ..pg_discovery_research import order, sources
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from ..pg_semantic_discovery import known

COPTIC = "coptic"
EGYPT = "egyptian-tomb-texts"


def _entity(misc):
    fields = [v[7:] for v in misc.split("|") if v.startswith("Entity=")]
    if len(fields) == 1:
        match = re.fullmatch(r"\(?([a-z]+)(?:-[^()]+)?\)", fields[0])
        if match:
            return match[1]


def _note(refs, task, word, label, parent):
    if label and label not in {"X", "_", "undefined", "unknown", "-"} and "?" not in label:
        refs[task][word][label].add(parent)


def _refs(*tasks):
    return {task: defaultdict(lambda: defaultdict(set)) for task in tasks}


def _coptic_file(path, allowed, refs):
    seen = set()
    parent = None
    run, runs = [], []
    previous = 0
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if not line or line.startswith("#"):
            if run:
                runs.append(tuple(run))
                run = []
            previous = 0
            if line.startswith("# newdoc id = "):
                name = line.partition(" = ")[2].strip()
                key = COPTIC + ":" + name
                parent = key if key in allowed and not name.startswith("sahidica.") else None
                if parent in seen:
                    raise ValueError("Repeated Coptic document")
                if parent:
                    seen.add(parent)
            continue
        if not parent:
            continue
        columns = line.split("\t")
        if len(columns) != 10:
            raise ValueError("Expected ten CoNLL-U columns")
        index, word = columns[:2]
        if re.fullmatch(r"\d+-\d+", index):
            continue
        if not index.isdigit():
            if not re.fullmatch(r"\d+\.\d+", index):
                raise ValueError("Invalid Coptic index")
            if run:
                runs.append(tuple(run))
                run = []
            continue
        pos = int(index)
        if pos <= previous:
            raise ValueError("Coptic word order mismatch")
        valid = word.isalpha() and all("COPTIC" in unicodedata.name(ch, "") for ch in word)
        if run and (not valid or pos != previous + 1):
            runs.append(tuple(run))
            run = []
        previous = pos
        if valid:
            if refs is None:
                run.append(word)
            else:
                _note(refs, "entity", word, _entity(columns[9]), parent)
                _note(refs, "pos", word, columns[3], parent)
    if seen != allowed:
        raise ValueError("Missing Coptic document or invalid publisher split")
    return runs


def _coptic(cache, train, held):
    train_path, dev_path = [sources.cached(cache, key, True) for key in sources.PANELS["P57"][COPTIC][0]]
    refs = _refs("entity", "pos")
    runs = _coptic_file(train_path, {x["group"] for x in train}, None)
    _coptic_file(dev_path, {x["group"] for x in held}, refs)
    return runs, refs


def _egyptian(records, train, held):
    parents = {}
    for row in train + held:
        for seq in row["sequences"]:
            key = tuple(seq)
            if key in parents:
                raise ValueError("Duplicate AES sentence in panel")
            parents[key] = row["group"]
    validation = {row["group"] for row in held}
    refs = _refs("gloss", "lemma", "pos")
    sentences = defaultdict(lambda: defaultdict(list))
    for doc in records:
        if doc["corpus"] != "bbawgrabinschriften":
            raise ValueError("Expected the P57 AES edition")
        tokens = doc["token"]
        seq = sources.egypt._sentence(tokens)
        if seq not in parents:
            continue
        parent = EGYPT + ":" + doc["text"]
        if parents[seq] != parent:
            raise ValueError("AES owner mismatch")
        sizes = [w["hiero_unicode"].count(";") for w in tokens]
        start = 0
        words = []
        for size in sizes:
            words.append("".join(seq[start:start+size]))
            start += size
        sentences[seq][tuple(words)].append(tokens if parent in validation else None)
    if parents.keys() != sentences.keys():
        raise ValueError("Missing eligible AES sentence")
    runs = []
    for seq, variants in sentences.items():
        if len(variants) != 1:
            continue
        parent = parents[seq]
        words, copies = next(iter(variants.items()))
        if parent in validation:
            for tokens in copies:
                for word, token in zip(words, tokens, strict=True):
                    for task, field in (("gloss", "cotext_translation"), ("lemma", "lemmaID"), ("pos", "pos")):
                        _note(refs, task, word, token.get(field), parent)
        else:
            runs.append(words)
    return runs, refs


def _audit(name, task, runs, refs, device, stage):
    dataset = name + "-" + task
    labels = {word: set(choices) for word, choices in refs.items()}
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        rows = known._evaluate(dataset, runs, labels, device, Path(tmp))
        audit = json.loads((Path(tmp) / f"p74-{dataset}.json").read_bytes())
    audit["reference_parents"] = {word: sorted(refs[word][label]) for word, label in audit["held_references"]}
    digest = fingerprint(repr((form, label, audit["reference_parents"][form])) for form, label in audit["held_references"])
    for row in rows:
        row["eval_sha256"] = digest
        if row["method"] == "context":
            row["control"] = "shuffled"
    audit.update(eval_sha256=digest, observations=[], scope="Illustrative pairs can share forms and source documents")
    audit.setdefault("comparison_coverage", 0.)
    held = dict(audit["held_references"])
    for pair in audit.get("strongest", [])[:10]:
        a, b = pair["left"], pair["right"]
        left, right = [audit["reference_parents"][form][0] for form in (a, b)]
        detail = f"{a} ({held[a]}) on {left} and {b} ({held[b]}) on {right} · similarity {pair['similarity']:.4f}"
        audit["observations"].append(dict(subject=f"{a} ↔ {b}", claim=f"Share the {name} {task} annotation",
                                          relation="supports" if pair["same_reference"] else "challenges", group=left,
                                          related_groups=[right] if right != left else [], split="validation",
                                          detail=detail, alternative="Shared sentence edges or editorial conventions may create similarity"))
    json_write(stage / f"p82-{dataset}.json", audit)
    return rows


def run(data, arm, device, stage):
    if arm not in ARMS:
        raise ValueError("Unknown P82 arm")
    panels = {name: cohort(data, name, arm) for name in (COPTIC, EGYPT)}
    for name, pair in panels.items():
        order._check(name, *pair)
    rows = []
    for name, pair in panels.items():
        if name == COPTIC:
            runs, refs = _coptic(data["cache"], *pair)
        else:
            path = sources.cached(data["cache"], "aes-tombs.json", True)
            runs, refs = _egyptian(json.loads(path.read_bytes()).values(), *pair)
        for task, labels in refs.items():
            rows.extend(_audit(name, task, runs, labels, device, stage))
    return rows
