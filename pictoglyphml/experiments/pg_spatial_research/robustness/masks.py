"""Synthetic gaps with the same pixel budget as the original square mask."""
import math

import numpy as np
import torch
from PIL import Image

from ..restore import damaged


SHAPES = ('square', 'crack', 'erosion', 'scratch', 'edge')


def _erosion(rng, height, width):
    def field(nodes):
        noise = rng.standard_normal((nodes, nodes)).astype(np.float32)
        return np.asarray(Image.fromarray(noise).resize((width, height), Image.Resampling.BICUBIC))

    return field(5) + .55 * field(11) + .25 * field(23)


def _crack(rng, x, y):
    knots = np.linspace(0, 1, 21)
    centres = np.linspace(*rng.uniform(.2, .8, 2), len(knots)) + rng.normal(0, .04, len(knots))
    centres = centres.clip(.1, .9)
    main = np.interp(y, knots, centres)
    start = rng.uniform(.25, .55)
    fork = np.interp(start, knots, centres)
    slope = rng.uniform(.75, 1.3) * (1 if fork < .5 else -1)
    branch = fork + slope * (y - start) + np.interp(y, knots, rng.normal(0, .025, len(knots)))
    return np.minimum(abs(x - main), np.where(y >= start, 1.5 * abs(x - branch), np.inf))


def _scratches(rng, x, y):
    count = rng.integers(6, 11)
    offsets = (np.arange(count) + rng.uniform(.15, .85, count)) / count
    slope = rng.uniform(-.6, .6)
    return np.minimum.reduce([abs(x - offset - (y - .5) * rng.normal(slope, .035)) / rng.uniform(.7, 1.3)
                              for offset in offsets])


def _distance(shape, rng, height, width):
    if shape == 'erosion':
        return _erosion(rng, height, width)
    transpose = rng.integers(2)
    if transpose:
        height, width = width, height
    x = np.linspace(0, 1, width)[None, :]
    y = np.linspace(0, 1, height)[:, None]
    if rng.integers(2):
        x = 1 - x
    if shape == 'edge':
        score = x - np.interp(y, np.linspace(0, 1, 15), rng.uniform(-.1, .1, 15))
    elif shape == 'crack':
        score = _crack(rng, x, y)
    else:
        score = _scratches(rng, x, y)
    return score.T if transpose else score


def mask_damage(target, ids, seed, ratio, shape):
    """Rank pixels without inspecting ink. Increase severity by growing the same irregular gaps."""
    if shape not in SHAPES or not 0 < ratio < 1:
        raise ValueError('Unknown mask shape or invalid ratio')
    if target.ndim != 4 or target.shape[1] != 1 or min(target.shape[-2:]) < 2:
        raise ValueError('Expected single-channel glyphs in NCHW format')
    if ids.shape != (len(target),) or ids.dtype not in (torch.int32, torch.int64) or (ids < 0).any():
        raise ValueError('Expected one non-negative integer index per glyph')
    if shape == 'square':
        return damaged(target, ids, seed, ratio)

    height, width = target.shape[-2:]
    side = max(1, min(height - 1, width - 1, round(math.sqrt(ratio) * min(height, width))))
    pixels = side ** 2
    masks = np.zeros((len(target), height * width), dtype=np.uint8)
    for row, index in zip(masks, ids.tolist()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, SHAPES.index(shape)]))
        scores = _distance(shape, rng, height, width)
        row[scores.argsort(axis=None, kind='stable')[:pixels]] = 1
    mask = torch.from_numpy(masks).reshape_as(target).to(target)
    return target * (1 - mask), mask
