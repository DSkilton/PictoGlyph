from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from pictoglyphml.experiments import mmm_mvp as mvp
from pictoglyphml.experiments import mmm_mvp_cached as cached
from pictoglyphml.experiments import mmm_context_ranking as context


class VisualMixture(nn.Module):
    def __init__(self, rgb_dim, shape_dim, classes, hidden=128, learned=True):
        super().__init__()
        self.rgb_dim = rgb_dim
        self.learned = learned
        self.rgb = nn.Sequential(nn.Linear(rgb_dim, hidden), nn.ReLU(), nn.Dropout(.2), nn.Linear(hidden, classes))
        self.shape = nn.Sequential(nn.Linear(shape_dim, hidden), nn.ReLU(), nn.Dropout(.2), nn.Linear(hidden, classes))
        self.gate = nn.Linear(rgb_dim + shape_dim, 2) if learned else None

    def forward(self, x):
        a = F.log_softmax(self.rgb(x[:, :self.rgb_dim]), dim=1)
        b = F.log_softmax(self.shape(x[:, self.rgb_dim:]), dim=1)
        log_weights = F.log_softmax(self.gate(x), dim=1) if self.learned else x.new_full((len(x), 2), -float(np.log(2)))
        scores = torch.logsumexp(torch.stack((a, b), dim=1) + log_weights.unsqueeze(-1), dim=1)
        return scores, log_weights.exp(), a, b


def fit(x, y, vx, rgb_dim, classes, seed, learned, device, epochs):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = VisualMixture(rgb_dim, x.shape[1] - rgb_dim, classes, learned=learned).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            scores, _, _, _ = model(xb)
            loss = F.nll_loss(scores, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        history.append({'epoch': epoch + 1, 'train_loss': total / len(x)})
        print(f'{"learned" if learned else "uniform"} epoch {epoch+1}/{epochs}: loss={total/len(x):.5f}', flush=True)
    model.eval()
    with torch.inference_mode():
        batches = [model(torch.from_numpy(vx[i:i+128]).to(device)) for i in range(0, len(vx), 128)]
        scores, gates, rgb, shape = [torch.cat(items).cpu().numpy() for items in zip(*batches)]
    return model, history, scores, gates, rgb, shape


def run(manifest, cache, audit, output, device='cpu', epochs=15):
    manifest, cache, audit, output = map(Path, (manifest, cache, audit, output))
    mvp.require(not output.exists() and not any(output.resolve().is_relative_to(p.resolve()) for p in (manifest.parent, cache, audit)), 'Choose a new output directory outside inputs')
    mvp.require(epochs > 0, 'Epochs must be positive')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows, split, key = cached.load_inputs(manifest, cache)
    audit_report, audit_hash = context.verify_audit(manifest, cache, audit, rows, split, key)
    refs = [r for r in rows if r['partition'] == 'reference']
    val = [r for r in rows if r['partition'] == 'validation']
    vectors = cached.load_vectors(cache, refs + val, key)
    x, vx = mvp.features(refs, vectors), mvp.features(val, vectors)
    rgb_dim = len(vectors[refs[0]['sha256'], 'rgb'])
    classes = sorted({r['gardiner_label'] for r in refs})
    mapping = {label: i for i, label in enumerate(classes)}
    y = np.asarray([mapping[r['gardiner_label']] for r in refs], dtype=np.int64)
    vy = [r['gardiner_label'] for r in val]
    hashes = context.fingerprints(manifest, cache, key, audit_hash, vectors, moe=__file__)
    report = {**hashes, 'partition': 'validation', 'seed': split['seed'], 'reference_images': len(refs), 'query_images': len(val), 'classes': len(classes), 'test_vectors_loaded': False, 'trainingDataApproved': False, 'databaseImportApproved': False, 'device': device, 'torch': str(torch.__version__), 'numpy': np.__version__, 'created_utc': datetime.now(timezone.utc).isoformat(), 'configuration': {'epochs': epochs, 'hidden_per_expert': 128, 'dropout': .2, 'batch_size': 128, 'optimizer': 'AdamW', 'learning_rate': .001, 'gate': 'dense softmax on visual features only', 'objective': 'negative log likelihood of probability mixture'}, 'limitations': audit_report['limitations'] + ['Dense two-expert visual mixture, not sparse MoE or archaeological contextual model. Validation only; single seed; differing parameter counts from MLP. Experts may collapse; gate weight is not causal attribution. Cache/source unchanged since audit assumed.'], 'models': {}, 'training_completed': False}
    parameters = {k: v for k, v in report['configuration'].items() if k not in ('gate', 'objective')}
    parameters.update(device=device, checkpoint='final_epoch')
    output.mkdir(parents=True, exist_ok=False)
    with context.capture_validation(output, 'mmm_moe', split['seed'], hashes, parameters, {'kind': 'none'}) as record:
        for name, learned in [('uniform', False), ('learned', True)]:
            model, history, scores, gates, rgb, shape = fit(x, y, vx, rgb_dim, len(classes), split['seed'], learned, device, epochs)
            report['models'][name] = {'metrics': mvp.metrics(scores, vy, classes, val, output / f'{name}_predictions.csv'), 'history': history, 'parameters': sum(p.numel() for p in model.parameters()), 'mean_gate': gates.mean(axis=0).tolist(), 'gate_std': gates.std(axis=0).tolist(), 'gate_rgb_over_0_9': float((gates[:, 0] > .9).mean()), 'gate_shape_over_0_9': float((gates[:, 1] > .9).mean())}
            torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()}, 'classes': classes, 'rgb_dim': rgb_dim, 'shape_dim': x.shape[1]-rgb_dim, 'hidden': 128, 'learned': learned}, output / f'{name}.pt')
            if learned:
                for expert, values in [('rgb', rgb), ('shape', shape)]:
                    report['models'][name][f'{expert}_expert_metrics'] = mvp.metrics(values, vy, classes, val, output / f'{expert}_expert_predictions.csv')
                report['models'][name]['equal_gate_ablation_metrics'] = mvp.metrics(np.logaddexp(rgb, shape) - np.log(2), vy, classes, val, output / 'equal_gate_ablation_predictions.csv')
                with (output / 'gate_weights.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['relative_path', 'style', 'document_component', 'rgb_weight', 'shape_weight'])
                    writer.writerows((r['relative_path'], r['style'], r['document_component'], float(g[0]), float(g[1])) for r, g in zip(val, gates))
            print(name, report['models'][name]['metrics']['all_queries'], flush=True)
        report['training_completed'] = True
        results = {f'{name}_{metric}': model['metrics']['all_queries'][metric] for name, model in report['models'].items() for metric in ('top_1', 'mrr')}
        predictions = [f'{name}_predictions.csv' for name in ('uniform', 'learned', 'rgb_expert', 'shape_expert', 'equal_gate_ablation')]
        context.complete_validation(output, record, report, [*predictions, 'uniform.pt', 'learned.pt', 'gate_weights.csv'], results)
    return report


def main():
    parser = argparse.ArgumentParser(description='MMM dense RGB/shape mixture-of-experts validation experiment')
    for name in ('manifest', 'cache', 'audit', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=15)
    a = parser.parse_args()
    run(a.manifest, a.cache, a.audit, a.output, a.device, a.epochs)


if __name__ == '__main__':
    main()
