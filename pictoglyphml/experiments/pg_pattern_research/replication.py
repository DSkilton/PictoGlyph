"""P98. Freeze an external replication test before admitting independently reviewed objects."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from ..pg_context_learning.study import ARMS, cohort, read_plan, saved
from ..pg_discovery_research import sources
from ..pg_extended_research.common import json_write, sha
from ..pg_integrated_research.design import fingerprint
from ..pg_sign_investigation import numbers


REASON = "A new independent collection is required. Repeated development objects cannot provide replication."
PROTOCOL = dict(version=1, primary="full", direction="positive excess over within-run shuffling",
                statistic="distinct supporting parents, maximum across the frozen shortlist",
                threshold=0.05, minimum_hits=2, minimum_opportunities=2,
                sensitivity="Selected arms reuse the same panel and cannot confirm the full arm independently.")
APPROVALS = ("approved_local_research", "reserved_excluded", "overlap_reviewed", "new_physical_parents",
             "frozen_before_access")
SIGN = re.compile(r"AB?[1-9][0-9]*")


def _opportunities(rows, signs):
    required = Counter(signs)
    return {row["group"] for row in rows if any(required <= Counter(run) for run in row["sequences"])}


def _audit(rows, patterns, device):
    from .motifs import replay

    if not rows or any(row.get("split") != "validation" for row in rows):
        raise ValueError("P98 replay requires validation parents")
    opportunities, hits, cases = set(), set(), []
    scores = replay(rows, patterns, device=device)
    for item, result in zip(patterns, scores, strict=True):
        possible = _opportunities(rows, item["signs"])
        parents = set(result["parents"])
        if item["signs"] != result["signs"] or not parents <= possible or len(parents) != result["hits"]:
            raise ValueError("Inconsistent recurrence witnesses")
        opportunities.update(possible)
        hits.update(parents)
        cases.append(dict(rank=item["rank"], signs=item["signs"], opportunities=len(possible),
                          hits=len(parents), expected=result["expected"], p_max=result["p_max"],
                          parents=sorted(parents)))
    return dict(parents=len(rows), opportunity_parents=len(opportunities), hit_parents=len(hits), patterns=cases)


def run(phase, data, arm, device, stage):
    if phase != "P98" or arm not in ARMS or data["shortlist"]["arm"] != arm:
        raise ValueError("P98 requires its own frozen arm")
    train, held = cohort(data, "linear-a", arm)
    panel = _audit(held, data["shortlist"]["patterns"], device)
    report = dict(status="BLOCKED_DATA", reason=REASON, arm=arm, protocol=PROTOCOL, development=panel,
                  reserved_test_evaluated=False, training_approved=False,
                  note="P91 development parents revisited. Coverage only, no independent evidence.")
    json_write(stage / "p98.json", report)
    observed = fingerprint(sorted(r["group"] for r in held))
    rows = [dict(dataset="linear-a-development", metric="parent_fraction", method=method, n=len(held),
                 train_n=len(train), eval_sha256=observed, value=panel[field] / len(held), status="COMPLETE")
            for method, field in (("opportunity", "opportunity_parents"), ("observed", "hit_parents"))]
    rows.append(dict(dataset="linear-a-independent", metric="familywise_recurrence", method="frozen", n=0,
                     train_n=len(train), eval_sha256="", status="BLOCKED_DATA", reason=REASON, value=None))
    return rows


def _keys(label):
    """Collapse face suffixes, spacing and punctuation. Include both IDs of joined fragments."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Need a parent catalogue ID")
    name = unicodedata.normalize("NFKC", label.strip()).upper().removeprefix("LINEAR-A:")
    key = "".join(c for c in name if c.isalnum() or c == "+")
    match = re.match(r"([^0-9]+)([0-9]+(?:\+[0-9]+)*)", key)
    if match:
        return {match[1] + str(int(i)) for i in match[2].split("+")}
    if not key.isalnum():
        raise ValueError("Invalid catalogue ID")
    return {key}


def _near(a, b):
    """A conservative full-object screen with both orientations checked by the caller."""
    width = max(len(a), len(b))
    edits = max(int(width >= 5), width // 10)
    if not edits:
        return a == b
    if abs(len(a) - len(b)) > edits:
        return False
    prev = list(range(len(b) + 1))
    for i, token in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j-1] + (token != other)))
        if min(row) > edits:
            return False
        prev = row
    return prev[-1] <= edits


def _exclusions(cache):
    """Screen all source parents, including faces and copies dropped before development partitioning."""
    sigla = sources.cached(cache, "sigla-corpus.json", True)
    gorila = numbers.cached(cache, numbers.FILE, True, numbers.SOURCE)
    identities, sequences = set(), set()
    for row in json.loads(sigla.read_bytes())["documents"]:
        identities.update(_keys(row["id"]))
        face = tuple(a["series"] + str(a["number"]) for a in row["attestations"]
                     if a["kind"] != "blank" and a["series"] in ("A", "AB") and type(a["number"]) is int)
        if face:
            sequences.add(face)
    for _, runs, _ in sources.catalogues.linear_a(sigla):
        sequences.add(tuple(t for run in runs for t in run))
    joined = defaultdict(list)
    for doc in json.loads(gorila.read_bytes()):
        identities.update(_keys(doc["id"]))
        for field in ("glyphs", "transcription"):
            codes = []
            for glyph in doc[field]:
                match = re.fullmatch("LINEAR A SIGN (AB?)([0-9]+)", unicodedata.name(glyph, ""))
                if match:
                    codes.append(match[1] + str(int(match[2])))
            if codes:
                sequences.add(tuple(codes))
                joined[field, tuple(sorted(_keys(doc["id"])))].extend(codes)
    sequences.update(map(tuple, joined.values()))
    return identities, sequences


def _screen(panel, plan_digest, lock_digest, exclusions):
    if (not isinstance(panel, dict) or panel.get("script") != "linear-a" or panel.get("unit") != "sign"
            or panel.get("plan_sha256") != plan_digest or panel.get("lock_sha256") != lock_digest
            or any(panel.get(k) is not True for k in APPROVALS)
            or any(not isinstance(panel.get(k), str) or not panel[k].strip()
                   for k in ("source", "edition", "licence", "reviewer"))
            or panel.get("reserved_test_evaluated", False) is not False):
        raise ValueError("Panel must be reviewed, independent and tied to the frozen P98 plan and lock")
    if not isinstance(panel.get("objects"), list) or not panel["objects"]:
        raise ValueError("No replication parents supplied")
    known, copies = map(set, exclusions)
    rows = []
    for item in panel["objects"]:
        if (not isinstance(item, dict) or set(item) != {"group", "aliases", "split", "ordered", "sequences"}
                or item["ordered"] is not True or item["split"] != "replication" or not isinstance(item["aliases"], list)):
            raise ValueError("Use ordered replication parents with a complete alias list")
        keys = _keys(item["group"])
        for alias in item["aliases"]:
            keys.update(_keys(alias))
        if known & keys:
            raise ValueError("Repeated catalogue parent, face or alias")
        known.update(keys)
        runs = item["sequences"]
        if (not isinstance(runs, list) or not runs or any(not isinstance(run, list) or not run or
                any(not isinstance(t, str) or not SIGN.fullmatch(t) for t in run) for run in runs)):
            raise ValueError("Use nonempty runs of A/AB identifiers with gaps kept separate")
        signs = tuple(t for run in runs for t in run)
        reverse = signs[::-1]
        if any(_near(signs, prior) or _near(reverse, prior) for prior in copies):
            raise ValueError("Exact, reversed or near-copy transcription")
        copies.add(signs)
        rows.append(dict(group=item["group"], ordered=True, sequences=runs, tokens=list(signs), split="validation"))
    return sorted(rows, key=lambda r: r["group"])


def _decision(case):
    if case["opportunities"] < PROTOCOL["minimum_opportunities"]:
        return "INSUFFICIENT_OPPORTUNITIES"
    if case["hits"] <= case["expected"]:
        return "NO_POSITIVE_EXCESS"
    if case["hits"] >= PROTOCOL["minimum_hits"] and case["p_max"] <= PROTOCOL["threshold"]:
        return "SUPPORTED"
    return "INCONCLUSIVE"


def _graph(result):
    nodes, edges = {}, []
    for index, case in enumerate(result["arms"]["full"]["patterns"]):
        signs = case["signs"]
        key = ("pair:" if len(signs) == 2 else "pattern:") + "linear-a:" + ":".join(signs)
        nodes[key] = dict(id=key, type="pattern", corpus="linear-a", label=" → ".join(signs), rank=case["rank"])
        test = f'replication:{result["panel_sha256"]}:{index}'
        nodes[test] = dict(id=test, type="assessment", label=case["decision"], phase="P98",
                           **{k: case[k] for k in ("hits", "expected", "p_max", "opportunities")})
        edges.append(dict(source=test, target=key, relation="assesses"))
        for parent in case["parents"]:
            oid = "object-" + fingerprint(["linear-a:" + parent.removeprefix("linear-a:")])[:24]
            nodes[oid] = dict(id=oid, label=parent, type="object", corpus="linear-a", split="replication")
            edges.append(dict(source=test, target=oid, relation="observed_on"))
    return dict(title="P98 · Independent panel", plan_sha256=result["plan_sha256"],
                note="Full shortlist only. Support tests order recurrence and cannot establish a translation.",
                credit=result["source"] + " · " + result["licence"], panel_sha256=result["panel_sha256"],
                reserved_test_evaluated=False, training_approved=False, nodes=list(nodes.values()), edges=edges)


def _locks(output):
    from . import study

    plan = read_plan(output)
    study.check_plan(plan)
    if "P98" not in plan["phases"]:
        raise ValueError("Expected the original pattern study")
    results = saved(output, plan)
    if len(results) != len(plan["phases"]) * len(ARMS):
        raise ValueError("Finish all study arms before replication")
    locked = {}
    for arm in ARMS:
        key = f"P98-{arm}"
        if "p98.json" not in results[key]["checksums"]:
            raise ValueError("Missing P98 lock")
        lock = json.loads((output / key / "p98.json").read_bytes())
        data = study.frozen_data(output, arm)
        patterns = data["shortlist"]["patterns"]
        expected = [(p["rank"], p["signs"]) for p in patterns]
        if (lock["arm"] != arm or lock["protocol"] != PROTOCOL or lock["status"] != "BLOCKED_DATA"
                or data["shortlist"]["arm"] != arm
                or [(p["rank"], p["signs"]) for p in lock["development"]["patterns"]] != expected):
            raise ValueError("Candidate order, arm or protocol changed after the freeze")
        locked[arm] = patterns
    if not locked["full"]:
        raise ValueError("No candidates to replicate")
    return locked, data["cache"], sha(output / "plan.json"), sha(output / "P98-full/p98.json")


def replicate(output: Path, panel: Path, digest: str, destination: Path):
    """One predeclared primary test and three descriptive sensitivity arms. Never update the source study."""
    if (destination.is_symlink() or destination.exists() or destination.parent.resolve() != output.parent.resolve()
            or panel.is_symlink() or panel.resolve().is_relative_to(output.resolve())):
        raise ValueError("Use a new sibling output and a separate regular panel file")
    locked, cache, plan_hash, lock_hash = _locks(output)
    exclusions = _exclusions(cache)
    if not panel.is_file():
        raise ValueError("Missing external panel")
    content = panel.read_bytes()
    if sha256(content).hexdigest() != digest.lower():
        raise ValueError("External panel SHA-256 mismatch")
    source = json.loads(content)
    rows = _screen(source, plan_hash, lock_hash, exclusions)
    result = dict(plan_sha256=plan_hash, lock_sha256=lock_hash, panel_sha256=digest.lower(),
                  source=source["source"], edition=source["edition"], licence=source["licence"],
                  protocol=PROTOCOL, arms={}, reserved_test_evaluated=False, training_approved=False,
                  prior_ids=len(exclusions[0]), prior_sequences=len(exclusions[1]))
    for arm, patterns in locked.items():
        audit = _audit(rows, patterns, "cpu")
        for case in audit["patterns"]:
            case["decision"] = _decision(case) if arm == "full" else "SENSITIVITY_ONLY"
        result["arms"][arm] = audit
    graph = _graph(result)
    destination.mkdir(mode=0o700)
    json_write(destination / "replication.json", result)
    json_write(destination / "graph.json", graph)
    json_write(destination / "checksums.json", {k: sha(destination / k) for k in ("replication.json", "graph.json")})
    print(f"P98 · {len(rows):,} external parents · {destination / 'replication.json'}")
    return result
