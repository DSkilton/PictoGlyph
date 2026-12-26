from __future__ import annotations

import torch
from torch.nn import functional as F


def classification(logits, targets, classes):
    mask = targets >= 0
    if not mask.any():
        raise ValueError('No supported evaluation targets')
    y, pred = targets[mask], logits[mask].argmax(1)
    confusion = torch.bincount(y * classes + pred, minlength=classes**2).reshape(classes, classes)
    support, predicted = confusion.sum(1), confusion.sum(0)
    tp = confusion.diag().float()
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    present = support > 0
    return {'val_loss': float(F.cross_entropy(logits[mask], y)), 'accuracy': float((y == pred).float().mean()), 'macro_f1': float(f1[present].mean()), 'balanced_accuracy': float(recall[present].mean()), 'supported': int(mask.sum()), 'total': len(targets), 'per_class_support': support.tolist(), 'per_class_recall': [float(recall[i]) if support[i] else None for i in range(classes)]}, confusion


@torch.inference_mode()
def ranks(ref, query, ref_labels, query_labels, device='cpu', query_batch=128, reference_batch=8192):
    if not len(ref) or not len(query):
        raise ValueError('Empty retrieval partition')
    ref, query = F.normalize(ref.float(), dim=1).to(device), F.normalize(query.float(), dim=1).to(device)
    ref_labels, query_labels = ref_labels.to(device), query_labels.to(device)
    result, nearest = [], []
    for start in range(0, len(query), query_batch):
        q, labels = query[start:start+query_batch], query_labels[start:start+query_batch]
        best = torch.full((len(q),), -torch.inf, device=device)
        best_id = torch.full((len(q),), len(ref), dtype=torch.long, device=device)
        top = best.clone()
        top_id = best_id.clone()
        for r in range(0, len(ref), reference_batch):
            scores = q @ ref[r:r+reference_batch].T
            score, index = scores.max(1)
            update = score > top
            top, top_id = torch.where(update, score, top), torch.where(update, index + r, top_id)
            match = labels[:, None].eq(ref_labels[r:r+reference_batch]) & (labels[:, None] >= 0)
            score, index = scores.masked_fill(~match, -torch.inf).max(1)
            update = score > best
            best, best_id = torch.where(update, score, best), torch.where(update, index+r, best_id)
        count = torch.zeros(len(q), dtype=torch.long, device=device)
        for r in range(0, len(ref), reference_batch):
            scores = q @ ref[r:r+reference_batch].T
            indices = torch.arange(r, r+scores.shape[1], device=device)
            count += ((scores > best[:, None]) | ((scores == best[:, None]) & (indices < best_id[:, None]))).sum(1)
        result.extend(torch.where(best_id < len(ref), count+1, 0).cpu().tolist())
        nearest.extend(top_id.cpu().tolist())
    n = len(result)
    return {'queries': n, 'unsupported_queries': sum(r == 0 for r in result), 'top_1': sum(r == 1 for r in result)/n, 'top_5': sum(0 < r <= 5 for r in result)/n, 'mrr': sum(1/r for r in result if r)/n, 'query_partition': 'validation', 'reference_partition': 'train', 'tie_policy': 'reference manifest order'}, result, nearest
