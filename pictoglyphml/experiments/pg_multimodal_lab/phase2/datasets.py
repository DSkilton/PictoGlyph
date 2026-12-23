from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import fcntl
import time
import re
import tarfile

import numpy as np
from PIL import Image, ImageOps

from ..data import Cohort, digest, load_manifest, normalise, read_rows, verify, write_json, write_rows

CATMUS = "CATMuS/medieval"
HONKOKU = "yuta1984/honkoku-lines"
REPOS = {"catmus": CATMUS, "honkoku": HONKOKU}
IMAGE_LICENSES = {"CC-BY-4.0", "PDM-1.0", "CC0-1.0"}


def select_files(kind, siblings, max_shards, max_bytes, max_file_bytes=None):
    eligible = []
    for item in siblings:
        name, size = item.rfilename, item.size
        if size is None or size <= 0 or (max_file_bytes is not None and size > max_file_bytes):
            continue
        if kind == "catmus" and name.startswith("train/") and name.endswith(".parquet"):
            match = re.search(r"\.C-(\d+)\.", name)
            key = int(match[1]) if match else 0
            eligible.append((key, name, size))
        elif kind == "honkoku" and name.startswith("data/") and name.endswith(".tar"):
            eligible.append((0, name, size))
    buckets = defaultdict(list)
    for key, name, size in sorted(eligible):
        buckets[key].append((name, size))
    selected, total = [], 0
    while any(buckets.values()) and len(selected) < max_shards:
        for key in sorted(buckets):
            if not buckets[key] or len(selected) >= max_shards:
                continue
            name, size = buckets[key].pop(0)
            if total + size <= max_bytes:
                selected.append((name, size))
                total += size
    if not selected:
        raise ValueError("No eligible publisher shards fit the download budget")
    return selected


def fetch(kind, output, revision, max_shards, max_gib, *, resume=False, max_shard_mib=None, attempts=3):
    from huggingface_hub import HfApi, hf_hub_download

    output = Path(output).resolve()
    if attempts < 1 or max_shards < 1 or not 0 < max_gib <= 100 or (max_shard_mib is not None and max_shard_mib <= 0):
        raise ValueError("Invalid acquisition bounds")
    settings = {"kind": kind, "repository": REPOS[kind], "requested_revision": revision, "max_shards": max_shards,
                "max_bytes": int(max_gib * 1024**3), "max_file_bytes": None if max_shard_mib is None else int(max_shard_mib * 1024**2)}
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = output / "download-plan.json"
        progress_path = output / "download-progress.json"
        final_path = output / "download.json"
        if final_path.exists() and not plan_path.exists():
            raise ValueError("Completed legacy acquisition; use its existing download.json or a fresh output.")
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            if not resume or plan["settings"] != settings:
                raise ValueError("Resume requires the original acquisition settings; use a new output for a different cohort.")
        else:
            info = HfApi().dataset_info(REPOS[kind], revision=revision, files_metadata=True)
            pinned = info.sha
            if not pinned or not re.fullmatch(r"[0-9a-f]{40}", pinned):
                raise ValueError("Could not resolve immutable dataset revision")
            selected = select_files(kind, info.siblings, max_shards, settings["max_bytes"], settings["max_file_bytes"])
            upstream = {item.rfilename: getattr(getattr(item, "lfs", None), "sha256", None) for item in info.siblings}
            plan = {"settings": settings, "revision": pinned, "files": [{"path": name, "bytes": size, "upstream_sha256": upstream[name]} for name, size in selected]}
            write_json(plan_path, plan)
        pinned = plan["revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", pinned):
            raise ValueError("Invalid pinned revision")
        planned = {item["path"]: item["bytes"] for item in plan["files"]}
        upstream = {item["path"]: item.get("upstream_sha256") for item in plan["files"]}
        if len(planned) != len(plan["files"]) or not planned or len(planned) > max_shards or sum(planned.values()) > settings["max_bytes"]:
            raise ValueError("Invalid planned file budget")
        records = {}
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            if progress["plan_sha256"] != digest(plan_path):
                raise ValueError("Acquisition plan changed")
            records = {r["path"]: r for r in progress["files"]}
            if not records.keys() <= planned.keys():
                raise ValueError("Unexpected completed shard")
        print(f"Acquisition revision {pinned}: {len(planned)} shards, {sum(planned.values()) / 1024**2:.1f} MiB", flush=True)
        for name, size in planned.items():
            expected = (output / name).resolve()
            valid_shard = (name.startswith("train/") and name.endswith(".parquet")) if kind == "catmus" else (name.startswith("data/") and name.endswith(".tar"))
            if not valid_shard or not expected.is_relative_to(output) or size <= 0 or (settings["max_file_bytes"] is not None and size > settings["max_file_bytes"]):
                raise ValueError(f"Invalid planned shard: {name}")
            if name in records:
                record = records[name]
                if record["bytes"] != size or not expected.is_file() or expected.stat().st_size != size:
                    raise ValueError(f"Previously verified shard missing or changed: {name}")
                verify(expected, record["sha256"])
                if upstream[name] and record["sha256"] != upstream[name]:
                    raise ValueError(f"Upstream digest mismatch: {name}")
                print(f"Verified existing {name}", flush=True)
                continue
            for attempt in range(1, attempts + 1):
                print(f"Downloading {name} ({size / 1024**2:.1f} MiB), attempt {attempt}/{attempts}", flush=True)
                try:
                    path = Path(hf_hub_download(REPOS[kind], name, repo_type="dataset", revision=pinned, local_dir=output)).resolve()
                except (OSError, RuntimeError) as exc:
                    if attempt == attempts:
                        raise
                    print(f"Download interrupted: {exc}; retrying", flush=True)
                    time.sleep(min(30, 2**attempt))
                    continue
                break
            if path != expected or not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"Unexpected file size or location: {name}")
            actual = digest(path)
            if upstream[name] and actual != upstream[name]:
                raise ValueError(f"Upstream digest mismatch: {name}")
            records[name] = {"path": name, "bytes": size, "sha256": actual}
            write_json(progress_path, {"plan_sha256": digest(plan_path), "files": list(records.values())})
        write_json(final_path, {"kind": kind, "repository": REPOS[kind], "revision": pinned,
                               "files": [records[name] for name in planned], "publisher_test_used": False})
        print(final_path, flush=True)


def catmus_rows(path, reference):
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    columns = ["im", "text", "shelfmark", "project", "century", "language", "region", "script_type", "gen_split"]
    if not set(columns).issubset(file.schema_arrow.names):
        raise ValueError(f"Unexpected CATMuS schema in {path}")
    offset = 0
    for batch in file.iter_batches(batch_size=32, columns=columns):
        for raw in batch.to_pylist():
            index = offset
            offset += 1
            if raw["gen_split"] != "train":
                continue
            shelfmark = str(raw["shelfmark"] or "").strip()
            project = str(raw["project"] or "").strip()
            image = raw["im"]
            text = str(raw["text"] or "").strip()
            if not shelfmark or not project or not text or not isinstance(image, dict) or not image.get("bytes"):
                continue
            century = raw["century"]
            ref = f"{reference}#row={index}"
            row = {"id": "catmus:" + sha256(ref.encode()).hexdigest(), "group": "catmus:" + " ".join(shelfmark.casefold().split()),
                   "source": "CATMuS:" + project, "script": "Latin", "language": str(raw["language"] or ""),
                   "region": "", "layout_region": str(raw["region"] or ""), "style": str(raw["script_type"] or ""), "label": "", "unit": "passage",
                   "text": text, "text_evidence": ref, "source_reference": ref, "alignment_status": "publisher_line_transcription",
                   "image_license": "CC-BY-4.0 (dataset card; underlying source review required)", "text_license": "CC-BY-4.0",
                   "original_group": shelfmark, "original_partition": "train", "publisher_gen_split": "train"}
            if isinstance(century, int) and 1 <= century <= 21:
                row.update(publisher_century=str(century), date_min=str((century - 1) * 100 + 1), date_max=str(century * 100), date_basis="manuscript_century", date_evidence=ref)
                if "salamanca" in shelfmark.casefold() and re.search(r"\b2011\b", shelfmark):
                    row.update(date_min="", date_max="", date_basis="", date_evidence="", date_review="CONFLICT_PENDING", date_review_reference="https://www.cervantesvirtual.com/obra/sumarios-de-historia-universal-y-de-espana-ms-2011-1054229/")
            yield row, image["bytes"]


def validate_catmus_development(row):
    if row.get("original_partition") != "train" or row.get("publisher_gen_split") != "train":
        raise ValueError("CATMuS row lacks both publisher training split guarantees; restage from verified source shards.")
    if "layout_region" not in row or (row.get("region") and not row.get("region_evidence")):
        raise ValueError("CATMuS geographic region must be separately evidenced; restage legacy layout metadata.")
    if row.get("date_review") == "CONFLICT_PENDING" and (row.get("date_min") or row.get("date_max")):
        raise ValueError("Conflicting manuscript date requires adjudication before chronology use.")


def honkoku_rows(path, reference):
    with tarfile.open(path, "r:") as archive:
        members = {m.name: m for m in archive.getmembers() if m.isfile()}
        for name in sorted(members):
            if not name.endswith(".json"):
                continue
            member = members[name]
            if member.size > 1024**2:
                raise ValueError("Unexpected Honkoku metadata size")
            with archive.extractfile(member) as stream:
                raw = json.load(stream)
            split = raw.get("split")
            text = str(raw.get("plain_text") or "").strip()
            if split not in ("train", "val") or raw.get("image_license") not in IMAGE_LICENSES or not text:
                continue
            distance = raw.get("edit_distance")
            if not isinstance(distance, (int, float)) or not 0 <= distance < .1:
                continue
            if not raw.get("item_id") or not raw.get("image_id") or not raw.get("iiif_region_url") or not raw.get("iiif_image_url"):
                continue
            image_name = name[:-5] + ".jpg"
            if image_name not in members or members[image_name].size > 20 * 1024**2:
                continue
            with archive.extractfile(members[image_name]) as stream:
                image = stream.read()
            ref = f"{reference}#{name}"
            row = {"id": "honkoku:" + str(raw["image_id"]), "group": "honkoku:" + str(raw["item_id"]),
                   "source": "Honkoku:" + str(raw.get("holding_institution") or raw.get("project_id") or "unknown"),
                   "script": "Japanese_mixed", "language": "Japanese", "label": "", "unit": "passage",
                   "text": text, "text_evidence": ref, "source_reference": ref, "original_group": str(raw["item_id"]),
                   "alignment_status": "automatic_line_alignment_filtered", "alignment_edit_distance": str(distance),
                   "image_license": raw["image_license"], "text_license": "CC-BY-SA-4.0",
                   "original_partition": split, "partition": "validation" if split == "val" else "train",
                   "iiif_image_url": str(raw["iiif_image_url"]), "iiif_region_url": str(raw["iiif_region_url"]), "page_index": str(raw.get("image_index", ""))}
            yield row, image


def choose_partitions(rows, kind, seed):
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 4:
        raise ValueError("Need at least four independent manuscripts/items; fetch more diverse shards")
    if kind == "catmus":
        rng = np.random.default_rng(seed)
        rng.shuffle(groups)
        held = set(groups[:max(2, len(groups) // 3)])
        for row in rows:
            row["partition"] = "validation" if row["group"] in held else "train"
    owners = defaultdict(set)
    for row in rows:
        owners[row["group"]].add(row["partition"])
    if any(len(v) != 1 for v in owners.values()):
        raise ValueError("Source item crosses partitions")
    if min(sum(v == {p} for v in owners.values()) for p in ("train", "validation")) < 2:
        raise ValueError("Need at least two independent items in each partition")


def stage(download, output, per_group, max_rows, seed):
    download, output = Path(download).resolve(), Path(output).resolve()
    record = json.loads((download / "download.json").read_text())
    kind = record["kind"]
    if record.get("repository") != REPOS.get(kind) or record.get("publisher_test_used") is not False or not re.fullmatch(r"[0-9a-f]{40}", record["revision"]):
        raise ValueError("Invalid source acquisition record")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rows, counts, ids, hashes, line_keys = [], Counter(), set(), set(), set()
    for item in record["files"]:
        name = item["path"]
        path = (download / name).resolve(strict=True)
        if not path.is_relative_to(download) or (kind == "catmus" and not name.startswith("train/")) or (kind == "honkoku" and not name.startswith("data/")):
            raise ValueError("Invalid publisher shard path")
        verify(path, item["sha256"])
        ref = f"https://huggingface.co/datasets/{REPOS[kind]}/blob/{record['revision']}/{name}"
        iterator = catmus_rows(path, ref) if kind == "catmus" else honkoku_rows(path, ref)
        for row, content in iterator:
            if counts[row["group"]] >= per_group or row["id"] in ids or len(rows) >= max_rows:
                continue
            line_key = (row["group"], row.get("page_index"), row["text"])
            if kind == "honkoku" and line_key in line_keys:
                continue
            checksum = sha256(content).hexdigest()
            if checksum in hashes:
                continue
            with Image.open(BytesIO(content)) as image:
                image.verify()
            filename = "images/" + checksum + ".img"
            (output / filename).write_bytes(content)
            row.update(image_path=filename, sha256=checksum, training_approved="false")
            rows.append(row)
            ids.add(row["id"])
            hashes.add(checksum)
            counts[row["group"]] += 1
            line_keys.add(line_key)
        print(f"{name}: {len(rows)} staged lines / {len(counts)} items", flush=True)
        if len(rows) >= max_rows:
            break
    choose_partitions(rows, kind, seed)
    write_rows(output / "manifest-staged.csv", rows)
    write_json(output / "staging.json", {"source": record, "download_record_sha256": digest(download / "download.json"), "manifest_sha256": digest(output / "manifest-staged.csv"), "counts": dict(Counter(r["partition"] for r in rows)), "groups": {part: len({r["group"] for r in rows if r["partition"] == part}) for part in ("train", "validation")}, "approval": "PENDING_HUMAN_RIGHTS_AND_OVERLAP_REVIEW"})
    print(output / "staging.json", flush=True)


def protected_identity(specs):
    ids, groups, hashes = set(), set(), set()
    for path, expected in specs:
        verify(path, expected)
        for row in read_rows(path):
            if not all(row.get(k) for k in ("id", "group", "sha256")):
                raise ValueError("Protected manifest lacks identity fields")
            ids.add(row["id"])
            groups.add(row["group"])
            hashes.add(row["sha256"].lower())
    return ids, groups, hashes


def line_features(path):
    with Image.open(path) as image:
        image = image.convert("L")
        if image.height > image.width * 2:
            image = image.rotate(90, expand=True)
        image = ImageOps.contain(image, (96, 24), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (96, 24), 255)
        canvas.paste(image, ((96 - image.width) // 2, (24 - image.height) // 2))
    ink = 1 - np.asarray(canvas, dtype=np.float32) / 255
    gx = np.diff(ink, axis=1, append=ink[:, -1:])
    gy = np.diff(ink, axis=0, append=ink[-1:, :])
    grad = np.stack([np.maximum(gx, 0), np.maximum(-gx, 0), np.maximum(gy, 0), np.maximum(-gy, 0)])
    pooled = grad.reshape(4, 6, 4, 24, 4).mean(axis=(2, 4)).ravel()
    return ink.ravel(), pooled


def approve(staged, expected, protected, reviewer, review_reference, output):
    staged, output = Path(staged).resolve(), Path(output).resolve()
    manifest = staged / "manifest-staged.csv"
    verify(manifest, expected)
    if not protected or not reviewer.strip() or not review_reference.strip():
        raise ValueError("Protected manifests, reviewer and documented rights/overlap review are mandatory")
    ids, groups, hashes = protected_identity(protected)
    rows = read_rows(manifest)
    if not rows or any(r.get("training_approved") != "false" or r.get("partition") not in ("train", "validation") or r.get("unit") != "passage" or not r.get("text_evidence") or not r.get("image_license") or not r.get("text_license") for r in rows):
        raise ValueError("Invalid staged dataset")
    for row in rows:
        if row.get("source", "").startswith("CATMuS:"):
            validate_catmus_development(row)
    if any(r["id"] in ids or r["group"] in groups or r["sha256"].lower() in hashes for r in rows):
        raise ValueError("Exact overlap with protected release; review before proceeding")
    output.mkdir(parents=True, exist_ok=False)
    features = [[], []]
    for row in rows:
        image = (staged / row["image_path"]).resolve(strict=True)
        if not image.is_relative_to(staged):
            raise ValueError("Image escaped staged directory")
        verify(image, row["sha256"])
        for dest, feature in zip(features, line_features(image), strict=True):
            dest.append(feature)
        row.update(training_approved="true", reviewer=reviewer, evidence=review_reference)
    approved = output / "manifest.csv"
    write_rows(approved, rows)
    digest_ = digest(approved)
    load_manifest(approved, digest_)
    views = {}
    for name, vectors in zip(("line-ink", "line-gradient"), features, strict=True):
        cache = output / f"{name}.npz"
        np.savez_compressed(cache, ids=np.array([r["id"] for r in rows], dtype=str), vectors=normalise(vectors))
        views[name] = {"path": str(cache), "sha256": digest(cache), "profile": "fixed aspect-preserving 24x96 line representation; no labels or fitted statistics", "uses_target_labels": False}
    config = {"manifest": str(approved), "manifest_sha256": digest_, "unit": "passage", "views": views, "text_views": {}, "max_train": len(rows), "max_validation": len(rows), "cohort_seed": 2026, "seeds": [17, 41, 83], "device": "cpu", "deep": False, "cpu_threads": 6, "permutations": 200}
    Cohort.create(config)
    write_json(output / "config.json", config)
    write_json(output / "approval.json", {"staged_manifest_sha256": expected, "approved_manifest_sha256": digest_, "protected_manifests": [{"path": str(p), "sha256": h} for p, h in protected], "reviewer": reviewer, "review_reference": review_reference, "exact_overlap": 0, "near_overlap": "human review required; not established by hash check", "reserved_test_evaluated": False})
    print(output / "config.json", flush=True)
