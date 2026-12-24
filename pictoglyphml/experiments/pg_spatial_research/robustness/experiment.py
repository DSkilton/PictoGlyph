"""Measure matched trajectories of frozen local update rules."""
from dataclasses import dataclass

import numpy as np
import torch

from ...pg_extended_research.baseline import GlyphCNN
from ..models import ConvRestorer, GridRestorer, composite
from ..recognition.evaluation import _load, _sheet
from ..recognition.metrics import measure
from ..restore import Glyphs, metric_result, metric_totals
from .confidence import assess
from .masks import SHAPES, mask_damage
from .neighbours import Gallery


STEPS = (4, 8, 12, 16, 20, 24, 32, 64)
EXTENSION_SEED = 91724


def schedule(plan):
    for shape in SHAPES:
        for ratio in (.4, .25, .6):
            for job in plan['jobs']:
                model, trained = job['model'], job['steps']
                if (model, trained) not in {('cnn', 1), ('grid', 8), ('nca', 8), ('nca', 16)}:
                    raise ValueError('Unexpected restoration architecture or training steps')
                if model == 'cnn':
                    steps = (1,)
                elif shape == 'square':
                    steps = STEPS if model == 'nca' else (4, 8, 16)
                else:
                    steps = (8, 16) if trained == 8 else (16,)
                yield dict(name=job['name'], seed=job['seed'], model=model, train_steps=trained,
                           shape=shape, ratio=ratio, steps=list(steps))


def trajectory(model, obs, mask, steps, original, extension):
    """Share the stochastic prefix. Preserve the old 16-step generator stream across batches."""
    if isinstance(model, ConvRestorer):
        yield 1, composite(model(obs, mask), obs, mask)
        return
    state = torch.cat((obs, obs.new_zeros(len(obs), model.channels - 1, *obs.shape[-2:])), dim=1)
    for step in range(1, max(steps) + 1):
        delta = model.rule(torch.cat((state, obs, mask), dim=1))
        if model.stochastic:
            rng = original if step <= 16 else extension
            delta = delta * (torch.rand(obs.shape, device=obs.device, generator=rng) < .5)
        state = state + delta
        state = torch.cat((state[:, :1] * mask + obs, state[:, 1:]), dim=1)
        if step in steps:
            if not torch.isfinite(state).all():
                raise FloatingPointError(f'Non-finite grid state at step {step}')
            yield step, composite(state[:, :1], obs, mask)


@dataclass
class Prediction:
    ranks: np.ndarray
    confidence: np.ndarray
    features: np.ndarray


class Experiment:
    def __init__(self, inputs, run):
        plan, rows, classes, dim = inputs
        settings = plan['settings']
        self.run = run
        self.device = run['device']
        self.batch = run['batch_size']
        self.groups = [row['group'] for row in rows]
        self.labels = [row['label'] for row in rows]
        self.truth = np.array([classes.get(row['label'], -1) for row in rows], dtype=np.int64)
        if not (self.truth >= 0).any():
            raise ValueError('Classifier supports no validation labels')
        dataset = Glyphs(rows, settings['image_root'], settings['size'])
        self.target = torch.stack([dataset[i][0] for i in range(len(rows))])
        self.ink = int((self.target >= .5).sum())
        self.classifier = _load(GlyphCNN(len(classes), dim), run['classifier'], run['classifier_sha256'], self.device)
        self.clean = self.classify(self.target)
        self.gallery = Gallery(self.clean.features, self.groups, self.truth) if len(rows) <= Gallery.MAX_ROWS else None
        self.clean_match = self.matches(self.clean)
        self.key = None
        self.models = {}

    def classify(self, ink):
        ranks, probs, vectors = [], [], []
        for chunk in ink.split(self.batch):
            rgb = (1 - chunk.to(self.device)).expand(-1, 3, -1, -1).contiguous()
            logits, features = self.classifier(rgb)
            if not torch.isfinite(logits).all() or not torch.isfinite(features).all():
                raise FloatingPointError('Non-finite classifier output')
            ranks.append(logits.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().numpy())
            probs.append(logits.softmax(dim=1).amax(dim=1).cpu().numpy())
            vectors.append(features.cpu().numpy())
        return Prediction(*map(np.concatenate, (ranks, probs, vectors)))

    def matches(self, prediction):
        if self.gallery is None:
            return None
        ids, scores = self.gallery.rank(prediction.features)
        return dict(**self.gallery.score(ids), indices=ids.tolist(), similarities=scores.tolist())

    def match_examples(self, image, match):
        chosen = {}
        for i, j in enumerate(match['indices']):
            if j < 0 or self.truth[i] < 0 or self.truth[j] < 0:
                continue
            outcome = 'Same sign' if self.truth[i] == self.truth[j] else 'Different sign'
            if outcome not in chosen:
                chosen[outcome] = dict(outcome=outcome, query=self.labels[i], neighbour=self.labels[j],
                                       group=self.groups[i], other_group=self.groups[j], cosine=match['similarities'][i],
                                       image=_sheet(self.obs[i], image[i], self.target[j]))
            if len(chosen) == 2:
                break
        return list(chosen.values())

    def controls(self, shape, ratio):
        if self.key == (shape, ratio):
            return
        ids = torch.arange(len(self.target))
        self.obs, self.mask = mask_damage(self.target, ids, self.run['mask_seed'], ratio, shape)
        self.damaged = self.classify(self.obs)
        self.damaged_match = self.matches(self.damaged)
        self.key = shape, ratio

    def run_job(self, job):
        name = job['name']
        if name not in self.models:
            model = ConvRestorer() if job['model'] == 'cnn' else GridRestorer(stochastic=job['model'] == 'nca')
            self.models[name] = _load(model, self.run['queue'] / name, self.run['weights'][name], self.device)
        self.controls(job['shape'], job['ratio'])
        original = torch.Generator(device=self.device).manual_seed(self.run['update_seed'])
        extension = torch.Generator(device=self.device).manual_seed(EXTENSION_SEED)
        results = {step: torch.empty_like(self.target) for step in job['steps']}
        for start in range(0, len(self.obs), self.batch):
            part = slice(start, start + self.batch)
            obs, mask = self.obs[part].to(self.device), self.mask[part].to(self.device)
            for step, image in trajectory(self.models[name], obs, mask, job['steps'], original, extension):
                results[step][part] = image.cpu()
        return [self.score(dict(job, steps=step), image) for step, image in results.items()]

    def score(self, case, image):
        if not torch.isfinite(image).all() or not torch.equal(image * (1 - self.mask), self.obs):
            raise ValueError('Invalid restoration or changed visible pixels')
        restored = self.classify(image)
        scores = measure(self.truth, self.groups, self.clean.ranks, self.damaged.ranks, restored.ranks)
        before, after = self.damaged.ranks[:, 0], restored.ranks[:, 0]
        policies = assess(self.truth, self.groups, before, after, self.damaged.confidence, restored.confidence)
        pixels = metric_result(metric_totals(image, self.target, self.mask))
        pixels.update(masked_fraction=pixels['masked_pixels'] / self.mask.numel(),
                      lost_ink_fraction=pixels['target_ink_pixels'] / self.ink if self.ink else None)
        predictions = dict(clean=self.clean.ranks[:, 0].tolist(), damaged=before.tolist(), restored=after.tolist(),
                           damaged_confidence=self.damaged.confidence.tolist(), restored_confidence=restored.confidence.tolist())
        record = dict(**case, **scores, pixels=pixels, policies=policies, predictions=predictions)
        if (case['model'], case['train_steps'], case['steps']) == ('nca', 8, 16):
            if self.gallery is not None:
                record['retrieval'] = dict(clean=self.clean_match, damaged=self.damaged_match, restored=self.matches(restored))
            if case['seed'] == 17 and case['ratio'] == .4:
                record['example'] = dict(shape=case['shape'], ratio=.4, image=_sheet(self.target[0], self.obs[0], image[0]))
                if self.gallery is not None:
                    record['example']['matches'] = self.match_examples(image, record['retrieval']['restored'])
        return record
