"""Replay the original restoration masks and classify each matched triplet."""
from base64 import b64encode
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from ...pg_extended_research.baseline import GlyphCNN
from ...pg_extended_research.common import verify
from ..models import ConvRestorer, GridRestorer, composite
from ..restore import Glyphs, damaged, metric_result, metric_totals
from .metrics import measure


def _load(model, folder, digest, device):
    path = folder / 'best.pt'
    verify(path, digest)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def _sheet(clean, observed, predicted):
    strip = torch.cat((clean, observed, predicted), dim=-1).squeeze(0)
    pixels = ((1 - strip).clamp(0, 1) * 255).round().byte().cpu().numpy()
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format='PNG')
    return 'data:image/png;base64,' + b64encode(buffer.getvalue()).decode('ascii')


class Evaluation:
    def __init__(self, rows, classes, dim, settings, run):
        self.run = run
        self.device = run['device']
        self.batch = settings['batch_size']
        self.labels = sorted(classes, key=classes.get)
        self.truth = np.array([classes.get(r['label'], -1) for r in rows], dtype=np.int64)
        if np.all(self.truth < 0):
            raise ValueError('The classifier supports no validation labels')
        self.groups = [r['group'] for r in rows]
        self.classifier = _load(GlyphCNN(len(classes), dim), run['classifier'], run['classifier_sha256'], self.device)
        dataset = Glyphs(rows, settings['image_root'], settings['size'])
        self.target = torch.stack([dataset[i][0] for i in range(len(dataset))])
        self.clean = self._classify(self.target)
        self.ratio = None
        self.name = None

    def _rank(self, ink):
        rgb = (1 - ink).expand(-1, 3, -1, -1).contiguous()
        logits, _ = self.classifier(rgb)
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite classifier outputs')
        return logits.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().numpy()

    def _classify(self, ink):
        return np.concatenate([self._rank(x.to(self.device)) for x in ink.split(self.batch)])

    def _controls(self, ratio):
        if self.ratio != ratio:
            self.observed, self.mask = damaged(self.target, torch.arange(len(self.target)), 8021, ratio)
            self.damaged = self._classify(self.observed)
            self.ratio = ratio

    def _examples(self, case, predictions, images):
        good_before = self.damaged[:, 0] == self.truth
        good_after = predictions[:, 0] == self.truth
        examples = []
        for outcome, chosen in [('fixed', ~good_before & good_after), ('broken', good_before & ~good_after)]:
            for i in np.flatnonzero(chosen)[:1]:
                examples.append(dict(case, outcome=outcome, validation_index=int(i), truth=self.labels[self.truth[i]],
                                     clean=self.labels[self.clean[i, 0]], damaged=self.labels[self.damaged[i, 0]],
                                     restored=self.labels[predictions[i, 0]],
                                     image=_sheet(self.target[i], self.observed[i], images[i])))
        return examples

    def evaluate(self, case, expected):
        name, ratio = case['name'], case['ratio']
        self._controls(ratio)
        if self.name != name:
            model = ConvRestorer() if case['model'] == 'cnn' else GridRestorer(stochastic=case['model'] == 'nca')
            self.model = _load(model, self.run['queue'] / name, self.run['weights'][name], self.device)
            self.name = name
        generator = torch.Generator(device=self.device).manual_seed(91723)
        totals = np.zeros(7)
        predictions, images = [], []
        for start in range(0, len(self.target), self.batch):
            part = slice(start, start + self.batch)
            obs, mask = self.observed[part].to(self.device), self.mask[part].to(self.device)
            logits = self.model(obs, mask, steps=case['steps'], generator=generator)
            restored = composite(logits, obs, mask)
            if not torch.isfinite(restored).all() or not torch.equal(restored[mask == 0], obs[mask == 0]):
                raise ValueError('Invalid restoration or visible pixels changed')
            totals += metric_totals(restored, self.target[part].to(self.device), mask)
            predictions.append(self._rank(restored))
            images.append(restored.cpu())
        replay = metric_result(totals)
        if any(replay[key] != expected[key] for key in ('masked_pixels', 'target_ink_pixels')):
            raise ValueError('Masked or target ink counts differ from the saved restoration run')
        replay['saved_mae'] = expected['masked_mae']
        replay['mae_difference'] = replay['masked_mae'] - replay['saved_mae']
        ranked = np.concatenate(predictions)
        scores = measure(self.truth, self.groups, self.clean, self.damaged, ranked)
        return dict(case, **scores, replay=replay, examples=self._examples(case, ranked, torch.cat(images)),
                    predictions=dict(truth=self.truth.tolist(), clean=self.clean[:, 0].tolist(),
                                     damaged=self.damaged[:, 0].tolist(), restored=ranked[:, 0].tolist()))
