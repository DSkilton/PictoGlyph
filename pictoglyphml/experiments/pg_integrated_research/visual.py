"""P11. Cross-typeface resemblance anchors and independent inscription-neighbour profiles."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from string import ascii_uppercase
from unicodedata import name

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ANCHORS = dict(zip('αβεζηικμνορτυχ', 'ABEZHIKMNOPTYX', strict=True))
LATIN = tuple(ascii_uppercase)
FAMILIES = {'GREEK': 'DejaVuSerif', 'LATIN': 'DejaVuSans'}


@lru_cache(maxsize=2)
def _font(script):
    from matplotlib import get_data_path
    from matplotlib.ft2font import FT2Font

    path = Path(get_data_path()) / 'fonts' / 'ttf' / (FAMILIES[script] + '.ttf')
    return ImageFont.truetype(str(path), 96), FT2Font(str(path)).get_charmap(), sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=128)
def _raster(letter):
    script = name(letter, '').split(' ')[0]
    if script not in FAMILIES or not letter.isalpha():
        raise ValueError('Expected one Greek or Latin letter')
    font, coverage, _ = _font(script)
    if ord(letter) not in coverage:
        raise ValueError(f'Missing font coverage for {letter}')
    left, top, right, bottom = font.getbbox(letter)
    image = Image.new('L', (right - left, bottom - top))
    ImageDraw.Draw(image).text((-left, -top), letter, font=font, fill=255)
    image = image.crop(image.getbbox())
    image.thumbnail((28, 28), Image.Resampling.LANCZOS)
    canvas = Image.new('L', (32, 32))
    canvas.paste(image, ((32 - image.width) // 2, (32 - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255


def render(letter):
    """Centre a printed capital on a 32×32 field. Higher values indicate ink."""
    if len(letter) != 1 or len(letter.upper()) != 1:
        raise ValueError('Expected one letter with a single capital form')
    return _raster(letter.upper()).copy()


def _shapes(letters):
    images = np.stack([render(c) for c in letters])
    dy, dx = np.gradient(images, axis=(1, 2))
    edges = np.stack([abs(dy), abs(dx), abs(dy + dx), abs(dy - dx)], axis=1)
    blocks = edges.reshape(len(letters), 4, 4, 8, 4, 8).mean(axis=(3, 5))
    return images.reshape(len(letters), -1), blocks.reshape(len(letters), -1)


def _profiles(rows, alphabet):
    counts = {x: (Counter(), Counter()) for x in alphabet}
    groups = Counter()
    for row in rows:
        if not row['ordered']:
            continue
        groups.update(set(row['tokens']))
        for seq in row['sequences']:
            for i, c in enumerate(seq):
                if c in counts:
                    counts[c][0][seq[i - 1] if i else None] += 1
                    counts[c][1][seq[i + 1] if i + 1 < len(seq) else None] += 1

    def features(hist, c):
        total = sum(hist.values())
        other = sorted((n for k, n in hist.items() if k not in (c, None)), reverse=True)
        top = (other + [0] * 8)[:8]
        return np.array([hist[None], hist[c], *top, sum(other[8:])], dtype=float) / total

    return {x: np.sqrt(np.concatenate([features(h, x) for h in pair])) for x, pair in counts.items()
            if groups[x] >= 5 and sum(pair[0].values()) >= 20}


def _similarity(a, b):
    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return unit(a) @ unit(b).T


def _context(left, right, greek):
    scores = np.full((len(greek), len(LATIN)), np.nan)
    if left and len(right) >= 2:
        ix = [greek.index(c) for c in left]
        jx = [LATIN.index(c) for c in right]
        scores[np.ix_(ix, jx)] = _similarity(np.stack(list(left.values())), np.stack(list(right.values())))
    return scores


def run(train, val, seed, latin_train=None):
    if any(row['split'] != 'train' for row in [*train, *(latin_train or [])]) or any(row['split'] != 'validation' for row in val):
        raise ValueError('Expected only development inputs in their correct partitions')
    if {r['group'] for r in train} & {r['group'] for r in val}:
        raise ValueError('Overlapping Greek groups')
    greek = sorted({c for row in val for c in row['tokens']})
    anchors = [i for i, c in enumerate(greek) if c in ANCHORS]
    if not train or not anchors:
        return dict(status='BLOCKED_DATA', metric='anchor_top1', value=None, baseline=None, n=len(anchors),
                    note='Need Greek training groups and validation occurrences of visual anchors.')

    pixels, edges = (_similarity(a, b) for a, b in zip(_shapes(greek), _shapes(LATIN), strict=True))
    shape = (pixels + edges) / 2
    target = np.array([LATIN.index(ANCHORS[greek[i]]) for i in anchors])
    left, right = _profiles(train, greek), _profiles(latin_train or [], LATIN)
    context = _context(left, right, greek)
    supported = np.isfinite(context)
    combined = shape.copy()
    for i, mask in enumerate(supported):
        if mask.any():
            neighbours = context[i, mask]
            combined[i, mask] += 0.25 * (neighbours - neighbours.mean())

    def best(scores):
        return np.nan_to_num(scores, nan=-np.inf).argmax(axis=1)

    def accuracy(scores):
        return float(np.mean((best(scores)[anchors] == target) & np.isfinite(scores[anchors, target])))

    ranked = np.argsort(-combined, axis=1, kind='stable')
    rng = np.random.default_rng(seed)
    shuffled = [float(np.mean(rng.permutation(len(LATIN))[ranked[anchors, 0]] == target)) for _ in range(200)]
    visual, stroke, neighbours = map(best, (pixels, edges, context))
    examples = [dict(greek=c, anchor=ANCHORS.get(c), visual=LATIN[visual[i]], stroke=LATIN[stroke[i]],
                     neighbours=LATIN[neighbours[i]] if supported[i].any() else None,
                     top3=[LATIN[j] for j in ranked[i, :3]], supported=bool(supported[i, LATIN.index(ANCHORS[c])]) if c in ANCHORS else None)
                for i, c in enumerate(greek)]
    has_context = bool(supported[anchors].any())
    mode = 'LiRE training neighbours' if has_context else 'Alphabet control only. No paired sequence profiles available'
    return dict(status='COMPLETE', metric='anchor_top1', value=accuracy(combined), baseline=1 / len(LATIN), n=len(anchors),
                note=f'{mode}. Modern typefaces, one vote per observed resemblance anchor. No ancient image, meaning or lineage inference.',
                fonts={family: _font(script)[2] for script, family in FAMILIES.items()}, candidate_count=len(LATIN),
                pixel_top1=accuracy(pixels), stroke_top1=accuracy(edges), shape_top1=accuracy(shape),
                neighbour_top1=accuracy(context) if has_context else None, supported_anchors=int(supported[anchors, target].sum()),
                shuffled_top1=float(np.mean(shuffled)), permutations=200, candidates=[examples[i] for i in anchors],
                unscored=[r for r in examples if r['anchor'] is None],
                method='Mean pixel and 4×4 edge cosines plus 0.25 × centred neighbour cosine where available. Unavailable pairs retain shape scores. '
                       'Training profiles use left/right boundaries, self-repeats and ranked other counts, with 5+ groups and 20+ tokens. '
                       'Neighbour-only misses count against the fixed denominator. Baseline is uniform chance across A–Z.')
