"""Controlled typography for P62 and P65. Fonts encode editorial choices."""
import json
import re
import unicodedata
from hashlib import sha256

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ..pg_context_learning import multimodal as photo
from ..pg_extended_research.common import json_write
from ..pg_integrated_research.design import fingerprint
from . import aegean


def alphabet(name):
    if name == "linear-b":
        return aegean.glyphs()[1]
    glyphs = {}
    for n in range(0x10600, 0x10780):
        match = re.fullmatch(r"LINEAR A SIGN (AB?)([0-9]+)", unicodedata.name(chr(n), ""))
        if match:
            glyphs[match[1] + str(int(match[2]))] = chr(n)
    return glyphs


def shapes(cache, name, signs):
    from matplotlib.ft2font import FT2Font
    path = cache / f"NotoSansLinear{name[-1].upper()}-Regular.ttf"
    cmap = FT2Font(str(path)).get_charmap()
    font = ImageFont.truetype(str(path), 80)
    images = {}
    for sign, char in alphabet(name).items():
        if sign not in signs or ord(char) not in cmap:
            continue
        x, y, w, h = font.getbbox(char)
        canvas = Image.new("L", (w-x, h-y))
        ImageDraw.Draw(canvas).text((-x, -y), char, fill=255, font=font)
        if canvas.getbbox():
            tile = ImageOps.pad(canvas.crop(canvas.getbbox()), (32,32), Image.Resampling.LANCZOS, color=0)
            images[sign] = np.asarray(tile, dtype=float)/255
    return images


def _normalised(images):
    vectors = images.reshape(len(images), -1)
    return vectors / np.maximum(1e-12, np.linalg.norm(vectors, axis=1, keepdims=True))


def _multiply(left, right, device):
    if device == "cpu":
        return left @ right.T
    import torch
    x, y = (torch.as_tensor(m, device=device) for m in (left, right))
    return (x @ y.T).cpu().numpy()


def correspondences(data, device, stage):
    """Only ask the same held questions as the structural analysis."""
    audit = json.loads((stage / "p62-correspondence.json").read_text())
    queries, b = audit["queries"], audit["b_candidates"]
    if not queries:
        return []
    signs = [q["a"] for q in queries]
    lookup_a = shapes(data["cache"], "linear-a", set(signs))
    lookup_b = shapes(data["cache"], "linear-b", set(b))
    def vectors(glyphs, codes):
        return _normalised(np.stack([glyphs.get(c, np.zeros((32,32))) for c in codes]))
    sim = _multiply(vectors(lookup_a, signs), vectors(lookup_b, b), device)
    credits = aegean._credits(-sim.round(10))
    matches = []
    for i, q in enumerate(queries):
        support = q["seen_a"] and q["a"] in lookup_a
        available = support and q["b"] in lookup_b
        credit = float(credits[i,b.index(q["b"]),1]) if available else 0.
        options = [b[j] for j in np.argsort(-sim[i],kind="stable")[:3]] if support else []
        matches.append(dict(a=q["a"], reference=q["b"], top3=options, credit=credit, supported=available))
    json_write(stage / "p62-font-control.json", matches)
    key = dict(dataset="linear-a-to-b-font", metric="top3", n=len(matches), train_n=len(b),
               eval_sha256=fingerprint(map(repr, zip(signs, [q["b"] for q in queries]))))
    values = dict(shape=np.mean([m["credit"] for m in matches]),
                  random=sum(m["supported"] for m in matches)*min(1,3/len(b))/len(matches))
    return [dict(key, method=k, value=float(v)) for k,v in values.items()]


def visual_votes(name, cache, train, val, labels, keys, truth, device):
    """Create simulated crops once per occurrence, then score with training templates only."""
    if name == "sicily-greek":
        from ..pg_symbol_research.appearance import _labels, _visual
        sample, panel = photo._simulation(train, True), photo._simulation(val, False)
        classes, y = _labels(sample)
        if list(panel.keys) != keys or panel.letters != truth:
            raise ValueError("Pixel and context panel mismatch")
        z = _visual(sample, panel, y, device).cpu().numpy().astype(float)
        values = np.zeros((len(keys),len(labels)))
        values[:,[labels.index(c) for c in classes]] = z - z.mean(1, keepdims=True)
        return values, np.ones(len(keys), bool), sha256(panel.images.tobytes()).hexdigest()
    if name not in ("linear-a", "linear-b"):
        return None
    refs = shapes(cache, name, set(labels) | set(truth))
    columns = [i for i,t in enumerate(labels) if t in refs]
    if len(columns) < 2:
        return None
    tiles = np.stack([refs[labels[j]] for j in columns])
    pixels = np.zeros((len(keys),32,32))
    seen = np.zeros(len(keys), bool)
    for i,(key,answer) in enumerate(zip(keys,truth,strict=True)):
        if answer in refs:
            seen[i] = True
            rng = np.random.default_rng(int.from_bytes(sha256(("P65:"+key).encode()).digest()[:8], "big"))
            dx, dy = rng.integers(0,3,2)
            crop = np.pad(refs[answer],1)[dy:dy+32,dx:dx+32]
            pixels[i] = np.clip(crop*(rng.random(crop.shape)<.10) + rng.normal(0,.12,crop.shape),0,1)
    values = np.zeros((len(keys),len(labels)))
    raw = _multiply(_normalised(pixels),_normalised(tiles),device)
    values[:,columns] = 25*(raw-raw.mean(1,keepdims=True))
    return values, seen, sha256(pixels.tobytes()).hexdigest()
