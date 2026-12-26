"""Local, reversible housekeeping. Run from the PictoGlyph development checkout."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

FOLDERS = ("submission", "submission-merged")
NOTEBOOK = "main.ipynb"
EXCLUDES = ("/main.ipynb", "/submission/", "/submission-merged/")
CANOPUS = "0df8a174e81e86976177a8e9ef28ca2b1cee9fe6"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)]).decode("utf-8", "surrogateescape")


def paths(*args):
    return set(git(*args).split("\0")) - {""}


def fingerprint(path):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    after = path.lstat()
    if (before.st_ino, before.st_mtime_ns, before.st_size) != (after.st_ino, after.st_mtime_ns, after.st_size):
        raise ValueError(f"File changed during backup: {path}")
    return {"bytes": after.st_size, "sha256": checksum}


def inventory(folder):
    if not os.path.lexists(folder):
        return None
    items = {}
    latest = 0
    pending = [folder]
    while pending:
        current = pending.pop()
        info = current.lstat()
        if current.name.casefold() == ".git" or current.is_symlink() or current.is_mount():
            raise ValueError(f"Refusing linked, mounted or Git path: {current}")
        key = current.relative_to(folder).as_posix()
        if stat.S_ISDIR(info.st_mode):
            pending.extend(current.iterdir())
            items[key] = None
        else:
            items[key] = fingerprint(current)
            latest = max(latest, info.st_mtime_ns)
    birth = int(subprocess.check_output(["stat", "-c", "%W", "--", str(folder)]))
    return {"entries": items, "modified": folder.stat().st_mtime_ns, "born": birth, "latest_file": latest}


def redundant(panels):
    if not all(panels.values()):
        return None, "Both folders must be present to compare them."
    older, newer = sorted(FOLDERS, key=lambda k: panels[k]["modified"])
    a, b = panels[older], panels[newer]
    if a["modified"] == b["modified"] or a["latest_file"] > b["latest_file"]:
        return None, "Folder and content dates do not establish which is older."
    if a["born"] and b["born"] and a["born"] > b["born"]:
        return None, "Creation and modification dates disagree."
    if not any(v and v["bytes"] for v in b["entries"].values()):
        return None, "The newer folder has no non-empty files."
    for path, item in a["entries"].items():
        if path not in b["entries"] or item != b["entries"][path]:
            return None, f"Older folder has unique or changed content at {path!r}."
    return older, f"All paths and file contents in {older} are present in {newer}."


def copy_checked(src, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as inp, target.open("xb") as out:
        shutil.copyfileobj(inp, out)
        out.flush()
        os.fsync(out.fileno())
    if fingerprint(target) != expected or fingerprint(src) != expected:
        raise ValueError(f"Backup verification failed: {src}")
    shutil.copystat(src, target)


def copy_tree(folder, target, snapshot):
    for rel, expected in snapshot["entries"].items():
        if expected is None:
            (target/rel).mkdir(parents=True, exist_ok=True)
        else:
            copy_checked(folder/rel, target/rel, expected)
    if inventory(target)["entries"] != snapshot["entries"]:
        raise ValueError(f"Incomplete folder backup: {folder}")


def protect():
    exclude = Path(git("rev-parse", "--git-path", "info/exclude").strip())
    if exclude.is_symlink():
        raise ValueError("Refusing linked Git exclusions")
    exclude.parent.mkdir(exist_ok=True, parents=True)
    lines = exclude.read_bytes().splitlines() if exclude.exists() else []
    rules = [r.encode() for r in EXCLUDES]
    if lines[-len(rules):] != rules:
        with exclude.open("ab") as f:
            f.write(b"\n" + b"\n".join(rules) + b"\n")
    for path in (NOTEBOOK, *(name + "/probe" for name in FOLDERS)):
        git("check-ignore", "-q", "--", path)


def parked_status(root, prior):
    result = {}
    for rel, record in prior["entries"].items():
        if record is None:
            continue
        other = root/rel
        if not other.is_file() or other.is_symlink() or not other.resolve().is_relative_to(root):
            result[rel] = "absent or indirect"
        else:
            result[rel] = "identical" if fingerprint(other) == record else "different"
    return result


def check_research_branches():
    refs = git("for-each-ref", "--format=%(refname:short)", "--no-merged=HEAD",
               "refs/heads/research", "refs/remotes/origin/research",
               "refs/heads/fix/post-submission-*", "refs/remotes/origin/fix/post-submission-*")
    return refs.splitlines()


def check_notebook(root):
    path = root/NOTEBOOK
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    changes = git("diff", "--name-status", "-M", CANOPUS, "HEAD", "--", "pictoglyphml")
    hits = []
    for line in changes.splitlines():
        if line.startswith("R"):
            _, old, new = line.split("\t")
            if old.endswith(".py") and Path(old).stem in text:
                hits.append({"old": old, "new": new})
    return hits


def run(previous, apply, retire):
    root = Path.cwd().resolve()
    if root != Path(git("rev-parse", "--show-toplevel").strip()).resolve() or git("branch", "--show-current").strip() != "development":
        raise ValueError("Run at the root of the development branch.")
    git("merge-base", "--is-ancestor", CANOPUS, "HEAD")
    if paths("ls-files", "-z", "--", NOTEBOOK, *FOLDERS):
        raise ValueError("Private paths are tracked. Stopping without changing them.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked files have local changes. Save them before running housekeeping.")
    if previous.is_symlink() or not previous.is_dir() or previous.resolve().parent != root.parent or not previous.name.startswith("pictoglyph-backup."):
        raise ValueError("Supply the existing sibling pictoglyph-backup directory.")
    previous = previous.resolve()
    old = inventory(previous)
    panels = {name: inventory(root/name) for name in FOLDERS}
    candidate, reason = redundant(panels)
    print(reason)
    untracked = paths("ls-files", "-z", "--others", "--exclude-standard")
    if os.path.lexists(root/NOTEBOOK):
        untracked.add(NOTEBOOK)
    local = {}
    for rel in sorted(untracked):
        if Path(rel).parts[0] in FOLDERS:
            continue
        if (root/rel).resolve() != root/rel:
            raise ValueError(f"Refusing non-local or linked file {rel}")
        local[rel] = fingerprint(root/rel)
    comparison = parked_status(root, old)
    remaining = check_research_branches()
    notebook = check_notebook(root)
    print(f"{len(local)} local files outside the submission folders · {len(comparison)} parked files")
    for rel, status in comparison.items():
        if status != "identical":
            print("Preserving parked file", status, rel)
    print("Research branches with outstanding commits", remaining)
    print("Possible old notebook references", len(notebook))
    if not apply:
        print("Preview only. Nothing changed.")
        return
    backup = Path(tempfile.mkdtemp(prefix="pictoglyph-private-", dir=root.parent))
    print("Local backup", backup, flush=True)
    bundle = backup/"history.bundle"
    git("bundle", "create", bundle, "--all")
    subprocess.run(["git", "bundle", "verify", str(bundle)], check=True, capture_output=True)
    for rel, expected in local.items():
        copy_checked(root/rel, backup/"files"/rel, expected)
    copy_tree(previous, backup/"parked", old)
    move = candidate if retire else None
    for name, snapshot in panels.items():
        if snapshot and name != move:
            copy_tree(root/name, backup/"files"/name, snapshot)
    protect()
    evidence = {"head": git("rev-parse", "HEAD").strip(), "previous": str(previous), "files": local,
                "parked_files": old, "comparison": comparison, "submissions": panels, "reason": reason,
                "notebook_references": notebook, "unmerged_research": remaining, "planned_move": move}
    (backup/"inventory.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if move:
        if any(inventory(root/n) != panels[n] for n in FOLDERS) or paths("ls-files", "-z", "--", *FOLDERS):
            raise ValueError("Submission data changed. Both originals retained.")
        destination = backup/"files"/move
        (root/move).rename(destination)
        try:
            if inventory(destination)["entries"] != panels[move]["entries"]:
                raise ValueError("Folder changed during move")
        except BaseException:
            if not os.path.lexists(root/move):
                destination.rename(root/move)
            raise
        print("Removed redundant folder from checkout. Original preserved at", destination)
    else:
        print("Submission folders left in place.")
    (backup/"COMPLETE").write_text("Verified\n")
    print("Backup verified", backup/"inventory.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-backup", required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="Verify a local backup and protect private paths")
    parser.add_argument("--retire-redundant", action="store_true", help="Move only a verified redundant older submission into the backup")
    args = parser.parse_args()
    os.umask(0o077)
    run(args.previous_backup, args.apply, args.retire_redundant)
