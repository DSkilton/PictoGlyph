"""Optional local research cohorts, using frozen publisher identities and disjoint development groups."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from ...datasets.leakage_audit import RELEASES
from ..pg_contextual_research import hiragana
from ..pg_extended_research.common import load_release, safe_image, verify

RELEASE = {"devanagari": RELEASES[0], "hiragana": RELEASES[1]}
LITTERARUM = "overnight-images-batch2/corpus-litterarum"
PIN = {
    "train-images.zip": "69c7d465559d43d11249ba8da420ce8a2da6f40342f35df09edcfb5598f59264",
    "train-labels.zip": "085969043d8f56f38e664a0a558b417bede61ec73398c2c05789721d9e257638",
    "data.yaml": "4364e6558901e71e37718759c96bee031608e10a738b606e5006d200345e5383",
}
LATIN_CLASSES = 73
CHECKS = ("rights", "canonical_labels", "provenance_groups", "cross_source_duplicates", "reserved_holdouts", "cohort_scope")
SPLITS = ("train", "calibration", "validation")
KEY = {"hiragana": "classical-hiragana", "devanagari": "devanagari", "litterarum": "litterarum"}
NAMES = {"hiragana": "Classical Hiragana", "devanagari": "Devanagari", "litterarum": "Manuscript Latin"}


def _child(base, relative):
    base = base.resolve(strict=True)
    path = base / relative
    if path.resolve(strict=True) != path or not path.is_relative_to(base):
        raise ValueError(f"Redirected source {path}")
    return path


def _context_file(root):
    path = root / "annotations/hiragana-context/context-approved.csv"
    if path.exists() or path.is_symlink():
        return _child(root, path.relative_to(root))
    return None


def _benchmark_paths(root, source):
    spec = RELEASE[source]
    directory = _child(root, "releases/" + spec.name)
    images = _child(root, "releases/" + spec.name.removesuffix("-approved") + "-candidate")
    return _child(directory, "manifest.csv"), _child(directory, "approval.json"), images


def _approval(root, source):
    manifest, approval, _ = _benchmark_paths(root, source)
    spec = RELEASE[source]
    verify(manifest, spec.sha256)
    raw = approval.read_bytes()
    report = json.loads(raw)
    job, status = ("modern-cnn", "APPROVED_LOCAL_BENCHMARK") if source == "devanagari" else (
        "ancient-cnn", "APPROVED_LOCAL_PUBLISHER_LABEL_BENCHMARK")
    if (report.get("status") != status or report.get("job_id") != job
            or report.get("training_approved") is not True or report.get("manifest_sha256") != spec.sha256
            or report.get("reviewer") != "DS" or not report.get("scope")
            or any(report.get("checks", {}).get(key) is not True for key in CHECKS)):
        raise ValueError(f"Missing scoped benchmark approval for {source}")
    result = dict(manifest_sha256=spec.sha256, approval_sha256=sha256(raw).hexdigest(), scope=report["scope"])
    if source == "hiragana":
        context = _context_file(root)
        if context:
            verify(context, hiragana.CONTEXT_SHA)
        result["context_sha256"] = hiragana.CONTEXT_SHA if context else None
    return result


def _class_names(directory):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Corpus Litterarum needs PyYAML for the pinned publisher class list") from exc
    config = yaml.safe_load((directory / "data.yaml").read_text(encoding="utf-8-sig"))
    names = config["names"]
    if isinstance(names, dict):
        labels = {int(k): v for k, v in names.items()}
        names = [labels[i] for i in range(len(labels))]
    if not isinstance(names, list) or len(names) != LATIN_CLASSES or int(config.get("nc", len(names))) != len(names):
        raise ValueError("Unexpected Corpus Litterarum class inventory")
    return [f"{i:02d} · {name}" for i, name in enumerate(names)]


def preflight(root: Path, data_root: Path, sources: list[str]) -> dict:
    """Bind exactly the selected inputs. The archived test and validation ZIPs are never opened."""
    if len(set(sources)) != len(sources) or set(sources) - KEY.keys():
        raise ValueError("Expected distinct additional sources from devanagari, hiragana and litterarum")
    result = {}
    for source in sources:
        if source == "litterarum":
            directory = _child(data_root, LITTERARUM)
            for name, expected in PIN.items():
                verify(_child(directory, name), expected)
            names = _class_names(directory)
            with ZipFile(directory / "train-images.zip") as images, ZipFile(directory / "train-labels.zip") as labels:
                photo, annotation, parents = _line_index(images, labels)
                partitions = _partition(parents.values(), latin=True)
                class_ids = {split: set() for split in SPLITS}
                count = 0
                for stem, member in annotation.items():
                    rows = _boxes(labels.read(member), (1, 1), names)
                    count += len(rows)
                    class_ids[partitions[parents[stem]]].update(row[-1] for row in rows)
                if len(class_ids["train"]) < 2 or not all(class_ids.values()):
                    raise ValueError("Insufficient annotated Latin lines for development")
            result[source] = dict(sha256=dict(PIN), scope="CC BY 4.0 · Corpus Litterarum v2 training lines only",
                                  images=len(photo), label_files=len(annotation), annotations=count, groups=len(partitions))
        else:
            result[source] = _approval(root, source)
    return result


def _partition(groups, latin=False):
    parents = sorted(set(groups), key=lambda g: (sha256(("pg123:" + g).encode()).digest(), g))
    hold = max(1, len(parents) * 15 // 100)
    if len(parents) <= (2 if latin else 1) * hold:
        raise ValueError("Not enough independent parents for development")
    result = dict.fromkeys(parents, "train")
    result.update(dict.fromkeys(parents[:hold], "calibration"))
    if latin:
        result.update(dict.fromkeys(parents[hold:2 * hold], "validation"))
    return result


def _grey(raw):
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > 60_000_000:
            raise ValueError("Unexpectedly large development image")
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        return white.convert("L")


def _tile(image):
    lo, hi = image.getextrema()
    if lo == hi:
        return None
    scaled = ImageOps.autocontrast(image)
    array = np.asarray(scaled)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    ink = ImageOps.invert(scaled) if np.median(border) >= 128 else scaled
    box = ink.point(lambda v: 255 if v >= 72 else 0).getbbox()
    if not box:
        return None
    tile = ImageOps.pad(ink.crop(box), (20, 20), method=Image.Resampling.LANCZOS, color=0)
    return np.asarray(ImageOps.expand(tile, 2), dtype=np.uint8).reshape(-1)


def _benchmark(root, source, evidence, counts):
    manifest, _, images = _benchmark_paths(root, source)
    rows = load_release(manifest, evidence["manifest_sha256"])
    verify(manifest, evidence["manifest_sha256"])
    training = _partition(row["group"] for row in rows if row["partition"] == "train")
    script = "Hiragana" if source == "hiragana" else "Devanagari"
    metadata = {}
    if evidence.get("context_sha256"):
        identities = {r["id"]: (r["sha256"], r["group"]) for r in rows if r["partition"] != "test"}
        metadata = hiragana._context(_context_file(root), identities)
    for i, row in enumerate(rows):
        if row["partition"] == "test":
            counts["reserved_unopened"] += 1
            continue
        parent = row["group"]
        part = training[parent] if row["partition"] == "train" else "validation"
        raw = safe_image(images, row, check=False).read_bytes()
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Development photo changed for {row['id']}")
        tile = _tile(_grey(raw))
        if tile is None:
            counts[f"blank_{part}"] += 1
            continue
        context = metadata.get(parent, {})
        start, end = hiragana._dates(context)
        label = row["reviewed_unicode"] if source == "devanagari" else chr(int(row["variant_unicode"][2:], 16))
        yield part, tile, label, dict(
            parent=parent, archive=row["source_archive"], member=row["source_member"], sha256=row["sha256"], id=row["id"],
            script=script, date_min=start, date_max=end, date_basis="catalogue_edition_date" if start is not None else "",
            region=context.get("region", ""), period=context.get("period", ""),
            material=context.get("material") or row["material"], representation=context.get("representation") or row["representation"])
        if (i + 1) % 32768 == 0:
            print(f"P116 · {script} · checked {i+1:,}/{len(rows):,} manifest rows", flush=True)


def _members(archive, suffixes):
    index = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if info.is_dir() or "__MACOSX" in path.parts or path.name.startswith("."):
            continue
        if path.suffix.lower() not in suffixes:
            continue
        if path.is_absolute() or ".." in path.parts or path.stem in index or info.file_size > 32 * 1024 ** 2:
            raise ValueError("Unsafe, ambiguous or excessive Corpus Litterarum member")
        index[path.stem] = info.filename
    return index


def _origin(stem):
    original = re.sub(r"(?i)(?:[._-](?:png|jpe?g))?\.rf\.[0-9a-f]+$", "", stem).casefold()
    page = re.match(r"(.+?)[_.-]+(?:line|ln|zeile|row|textline|l)[_.-]*\d+(?:[_.-].*)?$", original)
    if not page:
        page = re.match(r"(.+?[_.-](?:page|p|folio|fol)[_.-]*\d+[rv]?)[_.-].+$", original)
    return ("page:" + page[1]) if page else ("line:" + original)


def _boxes(raw, size, names):
    width, height = size
    boxes = []
    for index, line in enumerate(raw.decode("utf-8-sig").splitlines()):
        if not line.strip():
            continue
        label, *values = line.split()
        cls = int(label)
        coords = list(map(float, values))
        if not 0 <= cls < len(names) or not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError("Invalid normalised Corpus Litterarum class or coordinates")
        if len(coords) == 4:
            x, y, w, h = coords
            left, top, right, bottom = x - w/2, y - h/2, x + w/2, y + h/2
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[0::2], coords[1::2]
            left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
        else:
            raise ValueError("Expected normalised YOLO boxes or polygons")
        if left >= right or top >= bottom:
            raise ValueError("Empty Corpus Litterarum annotation")
        box = [max(0, math.floor(width*left)), max(0, math.floor(height*top)),
               min(width, math.ceil(width*right)), min(height, math.ceil(height*bottom))]
        boxes.append(((left+right)/2, (top+bottom)/2, index, box, names[cls]))
    return sorted(boxes)


def _line_index(images, labels):
    photo = _members(images, {".png", ".jpg", ".jpeg"})
    annotation = _members(labels, {".txt"})
    if not photo or not annotation or annotation.keys() - photo.keys():
        raise ValueError("Expected publisher training images with matching annotation stems")
    parents = {stem: "litterarum:" + _origin(stem) for stem in photo}
    return photo, annotation, parents


def _latin(data_root, counts):
    directory = data_root / LITTERARUM
    names = _class_names(directory)
    with ZipFile(directory / "train-images.zip") as images, ZipFile(directory / "train-labels.zip") as labels:
        photo, annotation, parents = _line_index(images, labels)
        partitions = _partition(parents.values(), latin=True)
        counts["page_grouped_lines"] = sum(g.startswith("litterarum:page:") for g in parents.values())
        counts["line_grouped_lines"] = len(photo) - counts["page_grouped_lines"]
        for stem, parent in sorted(parents.items()):
            if stem not in annotation:
                counts["unlabelled_lines"] += 1
                continue
            raw = images.read(photo[stem])
            digest = sha256(raw).hexdigest()
            line = _grey(raw)
            boxes = _boxes(labels.read(annotation[stem]), line.size, names)
            if not boxes:
                counts["unlabelled_lines"] += 1
            part = partitions[parent]
            for pos, (_, _, index, box, label) in enumerate(boxes):
                tile = _tile(line.crop(box))
                if tile is None:
                    counts[f"blank_{part}"] += 1
                    continue
                yield part, tile, label, dict(
                    parent=parent, archive=LITTERARUM + "/train-images.zip", member=photo[stem], sha256=digest,
                    annotation=annotation[stem], annotation_index=index, box=box, sequence="litterarum:" + stem,
                    position=pos, script="Latin", date_min=None, date_max=None, period="8th century (collection)",
                    material="", representation="manuscript line crop", region="")


def _credit(root, source):
    if source == "litterarum":
        return "Corpus Litterarum v2, Phillip Benjamin Ströbel (curator), e-codices CSG 11 and 70, https://doi.org/10.5281/zenodo.16995048, CC BY 4.0. Cropped training lines."
    if source == "devanagari":
        return "Acharya and Gyawali, Devanagari Handwritten Character Dataset, https://doi.org/10.24432/C5XS53, CC BY 4.0. Rescaled signs."
    report = json.loads(_benchmark_paths(root, source)[1].read_bytes())
    return " ".join(report["attribution"]) + " CC BY-SA 4.0. Rescaled signs."


def load(root: Path, data_root: Path, sources: list[str]):
    evidence = preflight(root, data_root, sources)
    bindings = {source: scope.copy() for source, scope in evidence.items()}
    splits = {split: {} for split in SPLITS}
    records = {split: {} for split in SPLITS}
    info = dict(names={}, tokens={}, counts={s: {} for s in SPLITS}, records=records, sources=evidence,
                credit="\n".join(_credit(root, s) for s in sources), reserved_test_evaluated=False, writer_disjoint_verified=False)
    parents, hashes = {}, {}
    for source in sources:
        key, stats = KEY[source], Counter()
        info["names"][key] = NAMES[source]
        samples = _latin(data_root, stats) if source == "litterarum" else _benchmark(root, source, evidence[source], stats)
        examples = defaultdict(list)
        for part, tile, token, record in samples:
            if parents.setdefault(record["parent"], part) != part or hashes.setdefault(record["sha256"], part) != part:
                raise ValueError("Source parent or image bytes cross partitions")
            examples[part].append((tile, token, record))
        vocabulary = sorted({token for _, token, _ in examples["train"]})
        if len(vocabulary) < 2 or not all(examples[part] for part in SPLITS):
            raise ValueError(f"Insufficient source coverage for {source}")
        info["tokens"][key] = vocabulary
        labels = {v: i for i, v in enumerate(vocabulary)}
        for part in SPLITS:
            pixels, tokens, provenance = zip(*examples[part])
            y = np.array([labels.get(token, -1) for token in tokens], dtype=np.int64)
            splits[part][key] = (np.stack(pixels), y)
            records[part][key] = list(provenance)
            info["counts"][part][key] = len(pixels)
            stats[f"unknown_{part}"] = int((y < 0).sum())
        evidence[source]["details"] = dict(stats)
        print(f"P116 · {key} · {len(labels)} classes · {dict(stats)}", flush=True)
    if preflight(root, data_root, sources) != bindings:
        raise ValueError("Additional source changed while loading")
    return splits, info
