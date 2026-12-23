"""Join an independently reviewed context export to an approved visual manifest."""
from pathlib import Path

from .data import read_rows, verify, write_rows, digest, load_manifest

ALLOWED = set("source script unit language style region material religion document_type date_min date_max latitude longitude damage text text_evidence source_reference sequence_id position sequence_evidence parallel_id parallel_evidence duplicate_cluster reviewer evidence date_basis date_evidence parallel_kind alignment_status".split())


def adapt(manifest, manifest_sha, context, context_sha, output):
    verify(manifest, manifest_sha)
    verify(context, context_sha)
    base = read_rows(manifest)
    additions = read_rows(context)
    if not base or not additions:
        raise ValueError("Both files must be nonempty")
    needed = {"id", "sha256", "group", "partition", "training_approved", "label"}
    if needed - base[0].keys() or {"id", "sha256"} - additions[0].keys():
        raise ValueError("Incompatible manifest or context contract")
    if set(additions[0]) - ALLOWED - {"id", "sha256"}:
        raise ValueError("Unrecognised context field; the join cannot alter release identity/approvals")
    index = {}
    reserved = {r["id"] for r in base if r["partition"] == "test"}
    for row in additions:
        if not row.get("reviewer") or not row.get("evidence"):
            raise ValueError("Context sidecar requires reviewer and evidence for each joined assertion")
        if row["id"] in index or row["id"] in reserved:
            raise ValueError("Duplicate or reserved context ID")
        index[row["id"]] = row
    if set(index) - {r["id"] for r in base}:
        raise ValueError("Context includes IDs not present in release")
    rows = []
    for record in base:
        row = {**record, "script": record.get("script", ""), "source": record.get("source", "")}
        if row["id"] in index:
            extra = index[row["id"]]
            if extra["sha256"].lower() != row["sha256"].lower():
                raise ValueError(f"Context checksum disagreement: {row['id']}")
            for key in ALLOWED.intersection(extra):
                if row.get(key) and extra[key] and row[key] != extra[key]:
                    raise ValueError(f"Conflicting assertion {row['id']}/{key}; review before joining")
                if extra[key]:
                    row[key] = extra[key]
        rows.append(row)
    output = Path(output).resolve()
    if output.is_relative_to(Path(manifest).resolve().parent):
        raise ValueError("Write outside original release directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        candidate = Path(folder) / "joined.csv"
        write_rows(candidate, rows)
        sha = digest(candidate)
        load_manifest(candidate, sha)
        os.link(candidate, output)
    return sha
