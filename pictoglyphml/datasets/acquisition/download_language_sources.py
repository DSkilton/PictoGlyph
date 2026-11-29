"""Acquire pinned language-matrix text corpora using the existing PictoGlyph downloader.

Preview by default. Downloaded corpora are raw research data, never approved
training examples, image annotations or ancient manuscript witnesses.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from acquisition_io import sha256_file

ROOT = Path("/mnt/i/PictoGlyph/data/research-datasets")
UD = "https://github.com/UniversalDependencies"
RELEASE = "r2.18"
SOURCES = (
    ("ud-ancient-hebrew", "Ancient_Hebrew-PTNK", "74ebceedb9d25d567e024b1ea55971cbde2422d8", "Ancient Hebrew", "Hebrew", "CC BY-SA 4.0"),
    ("ud-bengali", "Bengali-BRU", "b7ffa5a165f4d2b4808d9104ed2a96b98a1dfc28", "Bengali", "Bengali", "CC BY-SA 4.0"),
    ("ud-sanskrit", "Sanskrit-UFAL", "dfb6802fca96a447032a8b5743ab42d7507c4fec", "Sanskrit", "Devanagari (text representation)", "CC BY-SA 4.0"),
    ("ud-arabic", "Arabic-PADT", "5b1ad7e87c70b0e290f8499b64531c7d6a88eea0", "Arabic", "Arabic", "CC BY-NC-SA 3.0"),
    ("ud-hindi", "Hindi-HDTB", "144c3741fd6804c493fbe3235d88d07a46389bec", "Hindi", "Devanagari", "CC BY-NC-SA 4.0"),
    ("ud-russian", "Russian-SynTagRus", "6377522610550b696fcc70d39074d2ce03da0e7b", "Russian", "Cyrillic", "CC BY-NC-SA 4.0"),
    ("ud-hebrew", "Hebrew-HTB", "7fac1e5df74d9ebb7a58c1634214c0a07881be83", "Hebrew", "Hebrew", "CC BY-NC-SA 4.0"),
    ("ud-latin", "Latin-PROIEL", "9f48ad7a2e06eeba8184a6a276485f39d4e42c4f", "Latin", "Latin", "CC BY-NC-SA 3.0"),
    ("ud-japanese", "Japanese-GSD", "33e7310b58308e85fd2b33a2fc3ef3e434f821c7", "Japanese", "Japanese (mixed)", "CC BY-SA 4.0"),
    ("ud-korean", "Korean-GSD", "02c343e4e1e3180069f637e68a791ec6b96dd33a", "Korean", "Hangul", "CC BY-SA 4.0"),
    ("ud-chinese", "Chinese-GSD", "e0d85a020182e264d6384be2a59c0f4879a1cc35", "Chinese", "Han", "CC BY-SA 4.0"),
)


def catalogue():
    entries = {}
    for source_id, repo, sha, language, script, licence in SOURCES:
        name = f"UD_{repo}"
        entries[source_id] = {
            "id": source_id, "label": f"Universal Dependencies {repo} {RELEASE}",
            "group": "scripts", "scripts": [script], "language": language,
            "kind": "linguistically_annotated_text", "state": "ready", "method": "http",
            "landing": f"{UD}/{name}/tree/{sha}",
            "url": f"https://codeload.github.com/UniversalDependencies/{name}/zip/{sha}",
            "filename": f"{source_id}-{sha}.zip", "licence": licence, "git_commit": sha,
            "caution": "Raw CoNLL-U text only; annotation licence may differ from underlying text rights. "
                       "Review attribution, licence and access before reuse. No verified sign images or training approval.",
        }
    return entries


def acquire(entry, root, max_mb, max_extract_mb, core):
    folder = root / entry["group"] / entry["id"]
    archive = folder / entry["filename"]
    metadata = folder / "acquisition.json"
    if folder.is_symlink() or archive.is_symlink() or metadata.is_symlink():
        raise ValueError("Refusing symlinked acquisition paths")
    if archive.exists() or metadata.exists():
        if not archive.is_file() or not metadata.is_file():
            raise ValueError("Incomplete existing acquisition evidence; inspect manually")
        record = json.loads(metadata.read_text(encoding="utf-8"))
        if (record.get("source_url") != entry["url"] or record.get("local_filename") != archive.name
                or record.get("sha256") != sha256_file(archive)):
            raise ValueError("Existing archive provenance or checksum mismatch")
        core.validate_archive(archive)
        inventory = folder / "inventory.json"
        if (folder / "extracted").exists():
            if not inventory.is_file() or json.loads(inventory.read_text(encoding="utf-8")).get("archive_sha256") != record["sha256"]:
                raise ValueError("Existing extraction evidence mismatch")
            return "VERIFIED_ARCHIVE_REUSED"
    elif (folder / "extracted").exists():
        raise ValueError("Untracked extracted data; inspect manually")
    core.download_one(entry, root, max_mb, False, True, max_extract_mb, False)
    return "ACQUIRED_OR_RESUMED"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--all", action="store_true", help="Explicitly select every listed text source")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--acknowledge-access", action="store_true")
    parser.add_argument("--max-mb", type=int, default=1024)
    parser.add_argument("--max-extract-mb", type=int, default=8192)
    args = parser.parse_args(argv)
    entries = catalogue()
    if args.ids and args.all:
        parser.error("Choose --ids or --all")
    if args.ids and set(args.ids) - entries.keys():
        parser.error("Unknown source IDs")
    if args.execute and (not (args.ids or args.all) or not args.acknowledge_access):
        parser.error("--execute requires explicit selection and --acknowledge-access")
    if min(args.max_mb, args.max_extract_mb) < 1:
        parser.error("Size limits must be positive")
    selected = [entries[key] for key in dict.fromkeys(args.ids or entries)]
    if args.execute:
        import download_sources as core
    results = []
    for entry in selected:
        row = {"source_id": entry["id"], "language": entry["language"], "script": entry["scripts"][0],
               "licence": entry["licence"], "landing": entry["landing"], "commit": entry["git_commit"],
               "data_kind": entry["kind"], "trainingDataApproved": False, "status": "PLANNED"}
        if args.execute:
            try:
                row["status"] = acquire(entry, args.root, args.max_mb, args.max_extract_mb, core)
            except Exception as exc:
                row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        results.append(row)
    print(json.dumps({"release": RELEASE, "executed": args.execute, "sources": results}, indent=2))
    return int(any(row["status"] == "FAILED" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
