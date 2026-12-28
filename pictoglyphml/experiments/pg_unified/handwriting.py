"""A four-alphabet routing pilot using only Omniglot background images."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

REVISION = "057f034baf2ecb8530bc5710e5a23584d2a519cc"
URL = f"https://raw.githubusercontent.com/brendenlake/omniglot/{REVISION}/python/images_background.zip"
SHA256 = "ad41ab679c8b5d90b271ef46be6987cc81211774a695c29dcc5367b2b26ee640"
SIZE = 9464212
ALPHABETS = {
    "latin": ("Latin", 683, 26),
    "greek": ("Greek", 394, 24),
    "cyrillic": ("Cyrillic", 218, 33),
    "hiragana": ("Japanese_(hiragana)", 488, 52),
}
SUFFIXES = {"train": range(1, 13), "calibration": range(13, 17), "validation": range(17, 21)}
CREDIT = """Omniglot background images. Lake, B. M., Salakhutdinov, R., and Tenenbaum, J. B. (2015).
Human-level concept learning through probabilistic program induction. Science, 350(6266), 1332–1338.
https://github.com/brendenlake/omniglot

The MIT License (MIT)

Copyright (c) 2015 Brenden Lake

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _mark(seen, pixels, split):
    digest = sha256(pixels).digest()
    if seen.setdefault(digest, split) != split:
        raise ValueError("Duplicate handwriting across partitions")


def _pixels(raw, split, seen):
    with Image.open(BytesIO(raw)) as image:
        if image.format != "PNG" or image.size != (105, 105):
            raise ValueError("Unexpected Omniglot image")
        ink = ImageOps.invert(image.convert("L"))
    _mark(seen, ink.tobytes(), split)
    box = ink.getbbox()
    if not box:
        raise ValueError("Blank handwriting sample")
    crop = ink.crop(box)
    side = max(crop.size)
    square = Image.new("L", (side, side))
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    tile = ImageOps.expand(square.resize((20, 20), Image.Resampling.LANCZOS), 2)
    _mark(seen, tile.tobytes(), split)
    return np.asarray(tile, dtype=np.uint8).reshape(-1)


def load(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Expected the pinned Omniglot background archive")
    archive = path.read_bytes()
    if sha256(archive).hexdigest() != SHA256:
        raise ValueError("Omniglot background archive checksum mismatch")
    names = {key: key.title() for key in ALPHABETS}
    tokens = {key: [f"character{i+1:02d}" for i in range(n)] for key, (_, _, n) in ALPHABETS.items()}
    splits, seen, counts = {}, {}, {}
    with ZipFile(BytesIO(archive)) as source:
        for split, suffixes in SUFFIXES.items():
            splits[split], counts[split] = {}, {}
            for key, (folder, first, n) in ALPHABETS.items():
                samples = []
                for i, token in enumerate(tokens[key]):
                    for suffix in suffixes:
                        member = f"images_background/{folder}/{token}/{first+i:04d}_{suffix:02d}.png"
                        samples.append(_pixels(source.read(member), split, seen))
                splits[split][key] = np.stack(samples), np.repeat(np.arange(n, dtype=np.int64), len(suffixes))
                counts[split][key] = len(samples)
    info = dict(names=names, tokens=tokens, counts=counts, credit=CREDIT, url=URL, sha256=SHA256,
                suffixes={key: list(values) for key, values in SUFFIXES.items()},
                scope="Background only. Sample suffixes do not verify writer identity. Local character IDs only.",
                writer_disjoint_verified=False, reserved_test_evaluated=False)
    return splits, info
