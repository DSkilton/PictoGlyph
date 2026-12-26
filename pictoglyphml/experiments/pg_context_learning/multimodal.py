"""P33. Paired evidence ablations on real isolated glyphs and a separate printed-Greek simulation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from unicodedata import name

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from ..pg_contextual_research.hiragana import RELEASE_SHA
from ..pg_extended_research.common import json_write, load_release, safe_image
from ..pg_integrated_research import design, reasoning, visual
from ..pg_rosetta_research.align import ARMS

SEED = 17
EPOCHS = 6
BATCH = 256
SIZE = 32
FIELDS = ('region', 'material', 'period', 'representation')


@dataclass
class Panel:
    keys: list[str]
    groups: np.ndarray
    letters: list[str]
    images: np.ndarray
    adjacent: list[tuple[str, str]] | None = None

    def digest(self, records):
        image_sha = sha256(memoryview(self.images)).hexdigest()
        contexts = [[r['group'], _catalogue(r)] for r in records]
        queries = list(zip(self.keys, self.letters, self.groups.tolist(), strict=True))
        identity = json.dumps([image_sha, queries, contexts, self.adjacent], ensure_ascii=False)
        return image_sha, sha256(identity.encode()).hexdigest()


def _guard(train, val):
    if not train or not val or any(r['split'] != s for rows, s in ((train, 'train'), (val, 'validation')) for r in rows):
        raise ValueError('Expected labelled development splits only')
    if len({r['group'] for r in train + val}) != len(train) + len(val):
        raise ValueError('Duplicate group or leakage across development splits')


def _pixels(root, row):
    data = safe_image(root, row, check=False).read_bytes()
    if sha256(data).hexdigest() != row['sha256']:
        raise ValueError(f"Image checksum mismatch for {row['id']}")
    with Image.open(BytesIO(data)) as raw:
        if raw.width * raw.height > 60_000_000:
            raise ValueError('Image exceeds pixel limit')
        pic = ImageOps.exif_transpose(raw).convert('RGBA')
        white = Image.new('RGBA', pic.size, 'white')
        white.alpha_composite(pic)
        crop = ImageOps.pad(white.convert('L'), (SIZE, SIZE), Image.Resampling.LANCZOS, color=255)
        return 255 - np.asarray(crop, dtype=np.uint8)


def _photographs(root, train, val, arm):
    _guard(train, val)
    if arm not in ARMS:
        raise ValueError('Unrecognised training arm')
    manifest = load_release(root/'releases/hiragana-v1-approved/manifest.csv', RELEASE_SHA)
    images = root/'releases/hiragana-v1-candidate'
    panels = []
    for contexts, side in [(train, 'train'), (val, 'validation')]:
        index = {r['group']: i for i, r in enumerate(contexts)}
        if (side == 'validation' or arm == 'full') and set(index) != {r['group'] for r in manifest if r['partition'] == side}:
            raise ValueError(f'Incomplete {side} cohort')
        rows = [r for r in manifest if r['partition'] == side and r['group'] in index]
        letters = [chr(int(r['label'].split('U+')[-1], 16)) for r in rows]
        groups = np.array([index[r['group']] for r in rows])
        if not rows or Counter(zip(groups, letters)) != Counter((i, c) for i, r in enumerate(contexts) for c in r['tokens']):
            raise ValueError('Group or label counts differ from approved release')
        pixels = np.empty((len(rows), SIZE, SIZE), dtype='uint8')
        for i, row in enumerate(rows):
            pixels[i] = _pixels(images, row)
            if (i + 1) % 16384 == 0:
                print(f'P33 · {side} photos verified {i+1:,}/{len(rows):,}', flush=True)
        panels.append(Panel([r['id'] for r in rows], groups, letters, pixels))
    return panels


class UnsupportedTypeface(ValueError):
    pass


@lru_cache(maxsize=128)
def _glyph(letter, font_key):
    """Use a predeclared Greek inventory and check both fonts before rendering either split."""
    cap = letter.upper()
    if letter not in reasoning.BASIC or not name(letter, '').startswith('GREEK') or len(cap) != 1:
        raise UnsupportedTypeface('Unsupported Greek character in typeface simulation')
    if any(ord(cap) not in visual._font(k)[1] for k in ('GREEK', 'LATIN')):
        raise UnsupportedTypeface('Incomplete Greek coverage in simulation fonts')
    font = visual._font(font_key)[0]
    left, top, right, bottom = font.getbbox(cap)
    image = Image.new('L', (right - left, bottom - top))
    ImageDraw.Draw(image).text((-left, -top), cap, font=font, fill=255)
    if not image.getbbox():
        raise UnsupportedTypeface('Empty printed glyph')
    return np.asarray(ImageOps.pad(image.crop(image.getbbox()), (SIZE, SIZE), Image.Resampling.LANCZOS, color=0))


def _simulation(rows, training):
    if any(not r.get('ordered') for r in rows):
        raise ValueError('No verified sign order for the typeface simulation')
    queries = [(f"{r['group']}:{j}:{k}", i, seq[k], (seq[k-1], seq[k+1]))
               for i, r in enumerate(rows) for j, seq in enumerate(r['sequences']) for k in range(1, len(seq)-1)]
    if not queries:
        raise ValueError('No interior Greek positions')
    keys, groups, letters, adjacent = zip(*queries)
    images = np.empty((len(queries), SIZE, SIZE), dtype='uint8')
    for i, letter in enumerate(letters):
        if i == 0 or groups[i] != groups[i-1]:
            key = f"P33:{SEED}:{training}:{rows[groups[i]]['group']}"
            rng = np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8], 'big'))
        glyph = _glyph(letter, 'GREEK' if training else 'LATIN')
        visible = rng.random(glyph.shape) >= .90
        images[i] = np.clip(visible * glyph + rng.normal(0, 32, glyph.shape), 0, 255)
    return Panel(list(keys), np.asarray(groups), list(letters), images, list(adjacent))


def _catalogue(row):
    """Prefer an unambiguous 200-year bin and otherwise use the reviewed period under its own key."""
    attrs = {k: (k, v) for k, v in reasoning.fields(row)}
    if row.get('period'):
        attrs.setdefault('period', ('reviewed_period', row['period']))
    if row.get('representation'):
        attrs['representation'] = ('representation', row['representation'])
    return [attrs.get(k) for k in FIELDS]


def _encoded(training, validation):
    values = sorted({key for row in training for key in row if key is not None})
    indices = {k: i+1 for i, k in enumerate(values)}
    def encode(rows):
        return np.array([[indices.get(k, 0) for k in r] for r in rows], dtype=np.int64)
    return encode(training), encode(validation), values


def _neighbours(panel):
    if panel.adjacent is None:
        return []
    return [[('left', left), ('right', right), ('pair', left, right)] for left, right in panel.adjacent]


def _cnn(classes):
    from torch import nn
    layers = []
    for channels, filters in [(1, 24), (24, 48), (48, 64)]:
        layers.extend([nn.Conv2d(channels, filters, 3, padding=1), nn.BatchNorm2d(filters), nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64*4*4, classes))


def _fit(train, val, photos, device, output, dataset):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    _guard(train, val)
    sample, held = photos
    classes = sorted(set(sample.letters))
    if len(classes) < 2:
        raise ValueError('At least two training letters required')
    labels = {c: i for i, c in enumerate(classes)}
    truth = np.array([labels.get(c, -1) for c in held.letters])
    train_y = torch.tensor([labels[c] for c in sample.letters], device=device)
    priors = torch.bincount(train_y, minlength=len(classes)).float().log()
    priors = priors.log_softmax(0)
    meta, meta_val, fields = _encoded(list(map(_catalogue, train)), list(map(_catalogue, val)))
    text, text_val, tokens = _encoded(_neighbours(sample), _neighbours(held))
    torch.manual_seed(SEED)
    cnn = _cnn(len(classes)).to(device)
    features = nn.Embedding(1 + len(fields) + len(tokens), len(classes), padding_idx=0).to(device)
    nn.init.zeros_(features.weight)
    opt = torch.optim.AdamW([{'params': cnn.parameters(), 'lr': .002},
                             {'params': features.parameters(), 'lr': .025}], weight_decay=.001)

    def inputs(panel, attrs, context):
        image = torch.as_tensor(panel.images, device=device).unsqueeze(1)
        cat = torch.as_tensor(attrs[panel.groups], device=device)
        seq = torch.as_tensor(np.where(context > 0, context + len(fields), 0), device=device)
        return image, cat, seq

    image, cat, seq = inputs(sample, meta, text)
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        for ix in torch.randperm(len(sample.keys), device=device).split(BATCH):
            visual_vote = cnn(image[ix].float()/255.)
            catalogue = features(cat[ix]).sum(dim=1)
            votes = [visual_vote, catalogue, visual_vote + catalogue]
            if tokens:
                local = features(seq[ix]).sum(dim=1)
                votes.extend([local, local + catalogue, visual_vote + local, visual_vote + local + catalogue])
            loss = sum(cross_entropy(priors + logits, train_y[ix]) for logits in votes) / len(votes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite P33 training loss')
        print(f'P33 · {dataset} epoch {epoch+1}/{EPOCHS} loss {total.item()/len(sample.keys):.5f}', flush=True)

    cnn.eval()
    with torch.no_grad():
        image, cat, seq = inputs(held, meta_val, text_val)
        visual_vote = torch.cat([cnn(batch.float()/255.) for batch in image.split(BATCH)])
        catalogue = features(cat)
        metadata = catalogue.sum(dim=1)
        local = features(seq).sum(dim=1) if tokens else 0.
        shifted = np.roll(meta_val, 1, axis=0)[held.groups]
        permuted = features(torch.as_tensor(shifted, device=device)).sum(dim=1)
        scores = dict(prior=priors.expand_as(visual_vote), image=priors + visual_vote, metadata=priors + metadata,
                      combined=priors + visual_vote + local + metadata,
                      shuffled_metadata=priors + visual_vote + local + permuted)
        if tokens:
            scores.update(neighbours=priors + local, image_neighbours=priors + visual_vote + local,
                          neighbours_metadata=priors + local + metadata, image_metadata=priors + visual_vote + metadata)
        for i, field in enumerate(FIELDS if not tokens else FIELDS[:-1]):
            scores['without_' + field] = scores['combined'] - catalogue[:, i]
        if not all(torch.isfinite(z).all() for z in scores.values()):
            raise FloatingPointError('Invalid P33 scores')
        ranks = {k: z.argsort(dim=1, descending=True, stable=True)[:, :3].cpu().numpy() for k,z in scores.items()}

        leaders = torch.as_tensor(ranks['combined'], device=device)
        parts = dict(log_prior=scores['prior'], image_vote=visual_vote)
        if tokens:
            parts['neighbour_vote'] = local
        parts.update({field + '_vote': catalogue[:, i] for i, field in enumerate(FIELDS)})
        contributions = {k: vote.gather(1, leaders).cpu().numpy() for k, vote in parts.items()}
        contributions['total_logit'] = scores['combined'].gather(1, leaders).cpu().numpy()

    pixel_hash, digest = held.digest(val)
    np.savez_compressed(output/(dataset+'.npz'), ids=held.keys, groups=held.groups, classes=classes,
                        targets=held.letters, truth=truth, catalogue_ids=meta_val[held.groups],
                        adjacent=held.adjacent or [], **ranks, **contributions)
    weight_digest = sha256()
    for tensor in (*cnn.state_dict().values(), features.weight):
        weight_digest.update(tensor.detach().cpu().numpy().tobytes())
    json_write(output/(dataset+'.json'), dict(
        eval_sha256=digest, eval_pixels_sha256=pixel_hash, train_n=len(sample.keys), n=len(held.keys),
        weights_sha256=weight_digest.hexdigest(), train_pixels_sha256=sha256(memoryview(sample.images)).hexdigest(),
        train_groups=[r['group'] for r in train], eval_groups=[r['group'] for r in val],
        training_classes=classes, validation_supported=int((truth >= 0).sum()), catalogue_fields=FIELDS,
        supported_queries={k: int((meta_val[held.groups, i] != 0).sum()) for i, k in enumerate(FIELDS)},
        metadata_vocabulary=[None, *fields], neighbour_vocabulary=tokens,
        contribution_order=list(parts), contribution_units='additive logits for each combined top-three candidate',
        visual_source='damaged modern print' if tokens else 'approved isolated manuscript crops',
        fonts={split: dict(family=visual.FAMILIES[k], sha256=visual._font(k)[2])
               for split, k in [('train', 'GREEK'), ('validation', 'LATIN')]} if tokens else {},
        verified_sequence_order=bool(tokens), epochs=EPOCHS, seed=SEED, batch_size=BATCH,
        release_sha256=None if tokens else RELEASE_SHA, reserved_test_evaluated=False))
    return _metrics(dataset, digest, len(sample.keys), truth, held.groups, ranks)


def _metrics(dataset, digest, train_n, truth, groups, ranks):
    rows = []
    counts = np.bincount(groups)
    base = ranks['image'][:, 0] == truth
    for method, choices in ranks.items():
        hits = choices[:, 0] == truth
        by_group = np.bincount(groups, weights=hits)
        metrics = dict(top1=hits.mean(), top3=(choices == truth[:, None]).any(1).mean(),
                       equal_group_top1=np.mean(by_group[counts > 0] / counts[counts > 0]))
        for metric, value in metrics.items():
            rows.append(dict(dataset=dataset, method=method, metric=metric, value=float(value), n=len(truth),
                             train_n=train_n, eval_sha256=digest, supported=int((truth >= 0).sum()),
                             fixed_vs_image=int((hits & ~base).sum()), broken_vs_image=int((base & ~hits).sum())))
    return rows


def simulation(greek_train, greek_val, device, output):
    _guard(greek_train, greek_val)
    dataset = 'sicily-greek-synthetic'
    try:
        simulated = _simulation(greek_train, True), _simulation(greek_val, False)
    except (UnsupportedTypeface, ImportError, OSError) as error:
        return [dict(dataset=dataset, method='combined', metric='top1', status='BLOCKED_DATA', reason=str(error),
                     value=None, n=0, train_n=0, eval_sha256=design.fingerprint([r['group'] for r in greek_val]))]
    return _fit(greek_train, greek_val, simulated, device, output, dataset)


def run(root, train, val, arm, device, output, greek_train, greek_val):
    _guard(greek_train, greek_val)
    photos = _photographs(root, train, val, arm)
    rows = _fit(train, val, photos, device, output, 'hiragana-photos')
    del photos
    rows.extend(simulation(greek_train, greek_val, device, output))
    return rows
