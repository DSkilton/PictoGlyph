"""One class namespace per source alphabet, with immutable held-out panels."""
from collections import defaultdict
from hashlib import sha256
import re
from zipfile import ZipFile

import numpy as np

from ..pg_extended_research.common import verify
from ..pg_unified import handwriting

SPLITS = ("train", "calibration", "validation")
FOUR = {a[0] for a in handwriting.ALPHABETS.values()}


def key_for(folder):
    known = {v[0]: k for k, v in handwriting.ALPHABETS.items()}
    return known.get(folder, re.sub("[^a-z0-9]+", "-", folder.lower()).strip("-"))


def verify_background(archive):
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size != handwriting.SIZE:
        raise ValueError("Supply the original Omniglot images_background.zip")
    verify(archive, handwriting.SHA256)
    return handwriting.SHA256


def background(archive, panel):
    if panel not in {"four", "all"}:
        raise ValueError("Unknown alphabet panel")
    verify_background(archive)
    names, tokens = {}, {}
    splits = {p: {} for p in SPLITS}
    records = {p: {} for p in SPLITS}
    lookup = {i: split for split, ids in handwriting.SUFFIXES.items() for i in ids}
    with ZipFile(archive) as z:
        for member in sorted(z.namelist()):
            if not member.endswith(".png") or not member.startswith("images_background/"):
                continue
            _, folder, token, leaf = member.split("/")
            if panel == "four" and folder not in FOUR:
                continue
            key = key_for(folder)
            names[key] = folder.replace("_", " ")
            if token not in tokens.setdefault(key, []):
                tokens[key].append(token)
            suffix = int(leaf[:-4].split("_")[-1])
            partition = lookup[suffix]
            raw = z.read(member)
            tile = handwriting._pixels(raw, partition, {})
            image_list, label_list = splits[partition].setdefault(key, ([], []))
            image_list.append(tile)
            label_list.append(tokens[key].index(token))
            records[partition].setdefault(key, []).append(dict(
                parent=member, member=member, archive="images_background.zip", sha256=sha256(raw).hexdigest(),
                script=key, representation="Omniglot handwriting"))
    if len(names) != (4 if panel == "four" else 30):
        raise ValueError("Unexpected background panel")
    for part in splits.values():
        for key, (tiles, labels) in part.items():
            part[key] = np.stack(tiles), np.asarray(labels, dtype=np.int64)
    return splits, dict(names=names, tokens=tokens, records=records, credit=handwriting.CREDIT,
                        sources=dict(omniglot=dict(sha256=handwriting.SHA256, url=handwriting.URL, panel=panel)))


def _owners(info, splits):
    owners = {}
    for part in SPLITS:
        if set(splits[part]) != set(info["names"]):
            raise ValueError("Missing source alphabet")
        for key in info["names"]:
            tiles, labels = splits[part][key]
            records = info["records"][part][key]
            if not len(tiles) or len(tiles) != len(labels) or len(tiles) != len(records):
                raise ValueError("Inconsistent panel lengths")
            for row in records:
                for ident in ((key, row["parent"]), ("sha256", row["sha256"])):
                    if not ident[1] or owners.setdefault(ident, part) != part:
                        raise ValueError(f"Source identity crosses partitions in {key}")


def consolidate(splits, info):
    seen, dropped, counts = {}, {}, {}
    for part in reversed(SPLITS):
        dropped[part], counts[part] = {}, {}
        for key in info["names"]:
            tiles, labels = splits[part][key]
            if tiles.dtype != np.uint8 or tiles.shape[1:] != (576,):
                raise ValueError("Expected 24 by 24 ink tiles")
            keep = []
            for i, tile in enumerate(tiles):
                h = sha256(tile.tobytes()).digest()
                if seen.setdefault(h, part) == part:
                    keep.append(i)
            if not keep:
                raise ValueError("Duplicate filtering emptied a partition")
            dropped[part][key] = len(tiles) - len(keep)
            counts[part][key] = len(keep)
            if len(tiles) != len(keep):
                splits[part][key] = tiles[keep], labels[keep]
                records = info["records"][part][key]
                info["records"][part][key] = [records[i] for i in keep]
    for key, tokens in info["tokens"].items():
        support = sorted(set(splits["train"][key][1].tolist()))
        if not tokens or len(tokens) != len(set(tokens)) or min(support) < 0 or max(support) >= len(tokens):
            raise ValueError("Invalid training vocabulary")
        if len(support) != len(tokens):
            remap = {old: new for new, old in enumerate(support)}
            info["tokens"][key] = [tokens[i] for i in support]
            for part in SPLITS:
                tiles, y = splits[part][key]
                splits[part][key] = tiles, np.array([remap.get(i, -1) for i in y], dtype=np.int64)
    _owners(info, splits)
    info.update(counts=counts, duplicate_tiles_removed=dropped, reserved_test_evaluated=False)
    return splits, info


def load(root, data_root, sources, archive, panel):
    splits, info = background(archive, panel)
    if sources:
        from . import additional
        other, meta = additional.load(root, data_root, sources)
        if info["names"].keys() & meta["names"].keys():
            raise ValueError("Overlapping alphabet IDs")
        for part in SPLITS:
            splits[part].update(other[part])
            info["records"][part].update(meta["records"][part])
        for field in ("names", "tokens", "sources"):
            info[field].update(meta[field])
        info["credit"] += "\n" + meta["credit"]
    return consolidate(splits, info)


def subset(splits, info, arm):
    if arm == "full":
        return splits, info
    if arm != "selected":
        raise ValueError("Unknown study arm")
    result, rows, counts = {}, {}, {}
    for key, (x, y) in splits["train"].items():
        source = info["records"]["train"][key]
        groups = defaultdict(list)
        for i, row in enumerate(source):
            groups[row["parent"]].append(i)
        by_class = defaultdict(set)
        for group, indices in groups.items():
            for ix in indices:
                by_class[int(y[ix])].add(group)
        rng = np.random.default_rng(17)
        chosen = set()
        ordered = [g for g in sorted(groups)]
        rng.shuffle(ordered)
        for g in ordered[:max(1, len(groups) // 4)]:
            chosen.add(g)
        if all(len(items) == 1 for items in groups.values()):
            chosen.clear()
            for label, members in sorted(by_class.items()):
                selections = sorted(members)
                rng.shuffle(selections)
                chosen.update(selections[:max(1, len(selections) // 4)])
        else:
            for label, members in sorted(by_class.items(), key=lambda item: (len(item[1]), item[0])):
                if chosen.isdisjoint(members):
                    chosen.add(sorted(members)[int(rng.integers(len(members)))])
        ix = sorted(i for g in chosen for i in groups[g])
        result[key] = x[ix], y[ix]
        rows[key] = [source[i] for i in ix]
        counts[key] = len(ix)
    return {**splits, "train": result}, {
        **info, "records": {**info["records"], "train": rows}, "counts": {**info["counts"], "train": counts}}
