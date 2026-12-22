from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer, StandardScaler

REQUIRED = set("id group partition sha256 training_approved source script label".split())
META = ("script", "language", "style", "region", "material", "religion", "document_type", "date_min", "date_max", "latitude", "longitude")
NUMERIC = {"date_min", "date_max", "latitude", "longitude"}
PARTITIONS = {"train", "validation", "test"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if len(expected) != 64 or digest(path) != expected.lower():
        raise ValueError(f"Checksum mismatch: {path}")


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    rows = list(rows)
    fields = sorted({key for row in rows for key in row})
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalise(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def load_manifest(path, expected):
    verify(path, expected)
    rows = read_rows(path)
    if not rows or REQUIRED - rows[0].keys():
        raise ValueError(f"Required manifest fields: {sorted(REQUIRED)}")
    seen, owners, hashes = set(), {}, {}
    for row in rows:
        for key, value in row.items():
            row[key] = (value or "").strip()
        if not row["id"] or row["id"] in seen or not row["group"] or (row["partition"] != "test" and (not row["source"] or not row["script"])) or row["partition"] not in PARTITIONS:
            raise ValueError(f"Invalid manifest identity/partition: {row['id']}")
        sha = row["sha256"].lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"Invalid image digest: {row['id']}")
        row["sha256"] = sha
        for key in ("duplicate_cluster", "sequence_id", "parallel_id"):
            if row.get(key, "").casefold() in {"unknown", "uncertain", "none", "null", "n/a", "not recorded"}:
                row[key] = ""
        seen.add(row["id"])
        if sha in hashes:
            raise ValueError(f"Duplicate image bytes: {row['id']} and {hashes[sha]}")
        hashes[sha] = row["id"]
        for field in ("group", "duplicate_cluster", "sequence_id"):
            value = row.get(field)
            if value and owners.setdefault((field, value), row["partition"]) != row["partition"]:
                raise ValueError(f"Cross-partition {field}: {value}")
        if row["partition"] != "test" and row["training_approved"].lower() != "true":
            raise ValueError(f"Development row without explicit approval: {row['id']}")
        if row["partition"] != "test":
            for field in (*META, "damage", "duplicate_cluster", "parallel_id", "sequence_id"):
                if row.get(field, "").casefold() in {"unknown", "uncertain", "none", "null", "n/a", "not recorded"}:
                    row[field] = ""
            for field in NUMERIC:
                if row.get(field) and not np.isfinite(float(row[field])):
                    raise ValueError(f"Nonfinite {field}: {row['id']}")
            if row.get("date_min") and row.get("date_max") and float(row["date_min"]) > float(row["date_max"]):
                raise ValueError(f"Reversed date range: {row['id']}")
        if row.get("parallel_id") and not row.get("parallel_evidence"):
            raise ValueError(f"Parallel assertion without evidence: {row['id']}")
        if row.get("label"):
            row["label"] = row["script"] + "::" + row["label"]
    development = [r for r in rows if r["partition"] != "test"]
    if {r["partition"] for r in development} != {"train", "validation"}:
        raise ValueError("Both development partitions are required")
    return development, {r["id"] for r in rows if r["partition"] == "test"}


def bounded(rows, limit, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    keys = sorted(groups)
    np.random.default_rng(seed).shuffle(keys)
    picked, count = set(), 0
    for key in keys:
        if count + len(groups[key]) <= limit:
            picked.add(key)
            count += len(groups[key])
    if not picked:
        raise ValueError("No complete artefact groups fit the configured limit")
    return [r for r in rows if r["group"] in picked]


@dataclass(frozen=True)
class Cohort:
    train: list[dict]
    val: list[dict]
    reserved: set[str]

    @classmethod
    def create(cls, config, split="fixed", subset="all"):
        rows, reserved = load_manifest(config["manifest"], config["manifest_sha256"])
        unit = config.get("unit", "occurrence")
        if any(r.get("unit", "occurrence") != unit for r in rows):
            raise ValueError("Use a single granularity per manifest (occurrence or passage)")
        if split == "fixed":
            train = [r for r in rows if r["partition"] == "train"]
            val = [r for r in rows if r["partition"] == "validation"]
        elif split.startswith("source:"):
            source = split.split(":", 1)[1]
            held_groups = {r["group"] for r in rows if r["source"] == source}
            train = [r for r in rows if r["group"] not in held_groups]
            val = [r for r in rows if r["group"] in held_groups and r["source"] == source]
        else:
            raise ValueError(f"Unknown split {split}")
        if subset == "linked":
            train, val = ([r for r in partition if r.get("text") and r.get("text_evidence")] for partition in (train, val))
        elif subset == "sequence":
            if unit != "occurrence":
                raise ValueError("No eligible rows: sequence experiments require occurrence units")
            train, val = ([r for r in partition if r.get("sequence_id") and r.get("position") and r["label"] and r.get("sequence_evidence")] for partition in (train, val))
        elif subset != "all":
            raise ValueError(subset)
        if not train or not val:
            raise ValueError(f"No eligible rows for {split}/{subset}")
        seed = config.get("cohort_seed", 2026)
        train = bounded(train, config.get("max_train", 4000), seed)
        val = bounded(val, config.get("max_validation", 1500), seed + 1)
        for key in ("group", "duplicate_cluster", "sequence_id"):
            if {r.get(key) for r in train if r.get(key)} & {r.get(key) for r in val if r.get(key)}:
                raise ValueError(f"Leakage in constructed cohort: {key}")
        return cls(train, val, reserved)

    @property
    def rows(self):
        return self.train + self.val

    @property
    def groups(self):
        return np.array([r["group"] for r in self.val])

    def split(self, features):
        return features[:len(self.train)], features[len(self.train):]


def load_view(config, name, cohort):
    spec = config.get("views", {}).get(name) or config["text_views"][name]
    path = Path(spec["path"])
    verify(path, spec["sha256"])
    if path.suffix == ".npy":
        verify(spec["index"], spec["index_sha256"])
        ids = np.array([r[spec.get("id_key", "id")] for r in read_rows(spec["index"])], dtype=str)
        vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".npz":
        from zipfile import ZipFile
        with ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > config.get("max_npz_gib", 2) * 1024**3:
                raise ValueError("NPZ decompression budget exceeded; use NPY and index")
        with np.load(path, allow_pickle=False) as data:
            ids = data[spec.get("id_key", "ids")]
            vectors = data[spec.get("vector_key", "vectors")]
    else:
        raise ValueError("Expected .npz or .npy cache")
    if ids.ndim != 1 or ids.dtype.kind not in "US" or vectors.ndim != 2 or len(ids) != len(vectors):
        raise ValueError(f"Malformed cache: {name}")
    ids = [id.decode("utf-8") if isinstance(id, bytes) else str(id) for id in ids]
    if len(set(ids)) != len(ids) or cohort.reserved.intersection(ids):
        raise ValueError(f"Duplicate or reserved ID in cache: {name}")
    lookup = {id: i for i, id in enumerate(ids)}
    missing = [r["id"] for r in cohort.rows if r["id"] not in lookup]
    if missing:
        raise ValueError(f"{name} missing {len(missing)} matched-cohort IDs; first: {missing[0]}")
    return normalise(vectors[[lookup[r["id"]] for r in cohort.rows]])


def pixels(config, cohort, side=16):
    root = Path(config["image_root"]).resolve(strict=True)
    features = []
    for row in cohort.rows:
        path = (root / row["image_path"]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Image outside root")
        verify(path, row["sha256"])
        with Image.open(path) as image:
            image = ImageOps.contain(image.convert("L"), (side, side), Image.Resampling.LANCZOS)
            canvas = Image.new("L", (side, side), color=255)
            canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
            features.append(1 - np.asarray(canvas, dtype=np.float32).ravel() / 255)
    return normalise(features)


def reduce_train(train, val, dimension=96, seed=17):
    if train.shape[1] <= dimension:
        return normalise(train.toarray() if hasattr(train, "toarray") else train), normalise(val.toarray() if hasattr(val, "toarray") else val)
    n = min(dimension, train.shape[0] - 1, train.shape[1] - 1)
    if n < 1:
        raise ValueError("Not enough training data for reduction")
    model = TruncatedSVD(n_components=n, random_state=seed)
    return normalise(model.fit_transform(train)), normalise(model.transform(val))


def text_features(cohort, mode, seed, config=None):
    if mode.startswith("cache:"):
        return cohort.split(load_view(config, mode.split(":", 1)[1], cohort))
    if mode == "chars":
        vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=12000, lowercase=False)
    elif mode == "words":
        vectorizer = TfidfVectorizer(analyzer="word", token_pattern=r"[^\s]+", ngram_range=(1, 2), max_features=12000, lowercase=False)
    else:
        raise ValueError(mode)
    train = vectorizer.fit_transform([r["text"] for r in cohort.train])
    val = vectorizer.transform([r["text"] for r in cohort.val])
    return reduce_train(train, val, seed=seed)


def meta_features(cohort, fields=META, seed=17):
    def convert(row):
        output = {}
        for field in fields:
            value = row.get(field, "")
            if field in NUMERIC:
                if value:
                    number = float(value)
                    if not np.isfinite(number):
                        raise ValueError(f"Invalid metadata {field}")
                    output[field] = number
                output[field + "_present"] = float(bool(value))
            else:
                output[field] = value or "__missing__"
        return output
    model = DictVectorizer()
    train = model.fit_transform([convert(r) for r in cohort.train])
    val = model.transform([convert(r) for r in cohort.val])
    scaler = StandardScaler(with_mean=False).fit(train)
    return reduce_train(scaler.transform(train), scaler.transform(val), seed=seed)
