"""Controlled font-only benchmark with local vocabulary labels and separate random draws."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageFilter, ImageFont

FONTS = {
    "sicily-greek": "NotoSans-Regular.ttf",
    "coptic": "NotoSansCoptic-Regular.ttf",
    "egyptian-tomb-texts": "NotoSansEgyptianHieroglyphs-Regular.ttf",
    "cuneiform": "NotoSansCuneiform-Regular.ttf",
}
SAMPLES = {"train": 40, "calibration": 6, "validation": 8}
SEEDS = {"train": 115017, "calibration": 115042, "validation": 115073}
SIZE = 24


def _font(path):
    raw = path.read_bytes()
    with TTFont(BytesIO(raw)) as face:
        supported = {c for c, glyph in face.getBestCmap().items() if face.getGlyphID(glyph) != 0}
        names = face["name"]
        info = dict(file=path.name, sha256=sha256(raw).hexdigest(), credit=names.getDebugName(0),
                    version=names.getDebugName(5), licence=names.getDebugName(13))
    face = ImageFont.truetype(BytesIO(raw), 128, layout_engine=ImageFont.Layout.BASIC)
    return face, supported, info


def _resize(image, longest):
    scale = longest / max(image.size)
    size = tuple(max(1, round(v * scale)) for v in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


def _template(token, face, supported):
    if len(token) != 1 or ord(token) not in supported:
        return None
    mask = face.getmask(token, mode="L")
    bounds = mask.getbbox()
    if not bounds:
        return None
    image = Image.frombytes("L", mask.size, bytes(mask))
    return _resize(image.crop(bounds), 64)


def _variation(image, rng):
    hard = rng.random() < .35
    angle = rng.uniform(-12, 12) if hard else rng.uniform(-5, 5)
    image = image.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True)
    if hard and rng.random() < .35:
        thinner = image.filter(ImageFilter.MinFilter(3))
        image = Image.blend(image, thinner, .55)
    box = image.getbbox()
    longest = int(rng.integers(14 if hard else 17, 21))
    patch = np.array(_resize(image.crop(box), longest))
    h, w = patch.shape
    if rng.random() < (.7 if hard else .12):
        cut = int(rng.integers(2, 7 if hard else 4))
        x, y = int(rng.integers(w)), int(rng.integers(h))
        area = patch[max(0, y-cut//2):y+(cut+1)//2, max(0, x-cut//2):x+(cut+1)//2]
        if area.sum() < .45 * patch.sum():
            area.fill(0)
    strength = rng.uniform(.68, 1.0) if hard else rng.uniform(.88, 1.0)
    shading = rng.normal(strength, .13 if hard else .045, patch.shape)
    ink = np.clip(patch * shading, 0, 255).astype(np.uint8)
    x, y = (int(np.clip((SIZE-n)//2 + rng.integers(-1, 2), 2, SIZE-2-n)) for n in (w, h))
    canvas = np.zeros((SIZE, SIZE), dtype=np.uint8)
    canvas[y:y+h, x:x+w] = ink
    return canvas.ravel()


def render(bundle, font_root):
    """Return synthetic arrays per split and corpus. The same font is used throughout."""
    splits = {name: {} for name in SAMPLES}
    info = dict(fonts={}, coverage={}, samples_per_sign=SAMPLES.copy(), seeds=SEEDS.copy(),
                scope="Synthetic Noto glyphs only. Same typefaces across splits. No photographs or handwriting.",
                pixels="24 × 24, 0 background, 255 full ink", duplicates_retried=0)
    seen = set()
    for i, (name, filename) in enumerate(FONTS.items()):
        face, supported, info["fonts"][name] = _font(Path(font_root) / filename)
        vocab = list(bundle["memories"][name]["vocab"])
        images, missing = [], []
        for label, token in enumerate(vocab):
            image = _template(token, face, supported)
            if image is None:
                missing.append(token)
            else:
                images.append((label, image))
        info["coverage"][name] = dict(vocabulary=len(vocab), rendered=len(images), missing=missing)
        for split, count in SAMPLES.items():
            rng = np.random.default_rng([SEEDS[split], i])
            labels = np.repeat(np.asarray([k for k, _ in images], dtype=np.int64), count)
            pixels = np.empty((len(labels), SIZE * SIZE), dtype=np.uint8)
            for j, (_, image) in enumerate(images):
                for k in range(count):
                    for _ in range(32):
                        sample = _variation(image, rng)
                        key = sha256(sample).digest()
                        if key not in seen and sample.any():
                            seen.add(key)
                            pixels[j * count + k] = sample
                            break
                        info["duplicates_retried"] += 1
                    else:
                        raise ValueError(f"Insufficient unique synthetic variants for {name}")
            order = rng.permutation(len(labels))
            splits[split][name] = pixels[order], labels[order]
    return splits, info
