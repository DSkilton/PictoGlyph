import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
from pathlib import Path

from PIL import Image, ImageOps

SAMPLES = 32
MAX_BYTES = 12 * 1024 * 1024
MAX_EDGE = 640
MAX_SOURCE = 32 * 1024 * 1024


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def metadata(folder, name):
    record = json.loads((folder / name).read_text(encoding='utf-8'))
    if not isinstance(record, dict):
        raise ValueError('Invalid metadata file.')
    return record


def check_model(folder, release_hash, model_hash):
    info = metadata(folder, 'model.json')
    if (info['format'] != 'pictoglyph-glyphcnn-rgb64-v1' or info['script'] != 'Hiragana'
            or info['releaseSha256'] != release_hash or info['modelSha256'] != model_hash
            or digest(folder / 'model.onnx') != model_hash):
        raise ValueError('Model or release mismatch. Check the trusted export fingerprints.')
    return info['checkpointSha256']


def validation_records(manifest, release_hash, count):
    selected = []
    with manifest.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != release_hash:
            raise ValueError('Unexpected manifest fingerprint.')
        stream.seek(0)
        reader = csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
        for row in reader:
            if row['partition'].strip() != 'validation':
                continue
            if row['training_approved'].strip().lower() != 'true':
                raise ValueError('Unapproved validation record.')
            sha = row['sha256'].strip().lower()
            label = row['label'].strip()
            if not re.fullmatch('[a-f0-9]{64}', sha) or len(label) > 96 or not label.isprintable():
                raise ValueError('Invalid validation checksum or label.')
            selected.append((sha, label, row['image_path'].strip()))
    if len(selected) != count or len(selected) < SAMPLES:
        raise ValueError('Unexpected validation count or too few samples.')
    records = sorted(selected)[:SAMPLES]
    if len({sha[:16] for sha, _, _ in records}) != SAMPLES:
        raise ValueError('Duplicate validation sample key.')
    return records


def clean_image(root, relative, sha):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size > MAX_SOURCE:
        raise ValueError('Invalid validation image path or size.')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError('Image checksum mismatch.')
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > 60_000_000:
            raise ValueError('Validation image exceeds the pixel limit.')
        rgba = ImageOps.exif_transpose(source).convert('RGBA')
        canvas = Image.new('RGBA', rgba.size, 'white')
        canvas.alpha_composite(rgba)
        picture = canvas.convert('RGB')
    for edge in (MAX_EDGE, 448, 320, 256):
        picture.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        picture.save(buf, format='PNG')
        encoded = base64.b64encode(buf.getvalue()).decode('ascii')
        if len(encoded) <= MAX_BYTES // SAMPLES - 2048:
            return encoded
    raise ValueError('One sample exceeds the image budget.')


def build(args):
    release = args.release_sha256
    checkpoint = check_model(args.model, release, args.model_sha256)
    run = args.run
    if not run:
        matches = list((args.research_root / 'post-submission').glob('*/full-size64-s17'))
        if len(matches) != 1:
            raise ValueError('Specify the original run directory with --run or PG_CLASSIFIER.')
        run = matches[0]
    config = metadata(run, 'configuration.json')
    if (config['release_sha256'] != release or config.get('reserved_test_evaluated') is not False
            or digest(run / 'best.pt') != checkpoint):
        raise ValueError('Expected the original development run and checkpoint.')
    manifest = args.research_root / 'releases' / 'hiragana-v1-approved' / 'manifest.csv'
    records = validation_records(manifest, release, metadata(run, 'cohort.json')['validation'])
    root = args.image_root or Path(config['image_root'])
    if not args.image_root and not root.is_absolute():
        root = Path(os.environ.get('PG_RESEARCH_CODE', '.')) / root
    root = root.resolve(strict=True)
    samples = [{'key':sha[:16], 'label':label, 'image':clean_image(root, path, sha)} for sha, label, path in records]
    pack = {'format':'pictoglyph-validation-v1', 'version':args.model_sha256[:16], 'samples':samples}
    data = json.dumps(pack, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(data) > MAX_BYTES:
        raise ValueError('Validation pack exceeds 12 MiB.')
    return data


def save_new(path, data):
    with open(path, 'xb', opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        if stat.S_IMODE(os.fstat(stream.fileno()).st_mode) != 0o600:
            raise ValueError('Choose a new file inside your private WSL home directory. The empty file was left in place.')
        stream.write(data)


def sha256(value):
    if not re.fullmatch('[0-9a-fA-F]{64}', value):
        raise argparse.ArgumentTypeError('Expected a full SHA-256 fingerprint.')
    return value.lower()


def main():
    parser = argparse.ArgumentParser(description='Prepare 32 approved validation samples locally for the academic portal.')
    parser.add_argument('--release-sha256', type=sha256, required=True)
    parser.add_argument('--model-sha256', type=sha256, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--research-root', type=Path, default=os.environ.get('PICTOGLYPH_RESEARCH_ROOT'))
    parser.add_argument('--run', type=Path, default=os.environ.get('PG_CLASSIFIER'))
    parser.add_argument('--image-root', type=Path, default=os.environ.get('PG_IMAGE_ROOT'))
    parser.add_argument('--model', type=Path, default=Path(os.environ.get('PG_MSC_WORK', Path.home() / 'pictoglyph-msc-private')) / 'model')
    args = parser.parse_args()
    if args.research_root is None:
        parser.error('Specify --research-root or set PICTOGLYPH_RESEARCH_ROOT.')
    try:
        save_new(args.output, build(args))
    except FileExistsError:
        parser.error('Output already exists. Choose another filename.')
    except (OSError, ValueError, KeyError, AttributeError, TypeError, RuntimeError, csv.Error, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    print(f'Created a private pack with {SAMPLES} validation samples. No images were uploaded.')


if __name__ == '__main__':
    main()
