"""Descriptive retrieval against clean glyphs from other validation manuscripts."""
from collections import defaultdict

import numpy as np


def _unit(features, shape):
    x = np.asarray(features, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError('Expected finite embeddings in validation order')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


class Gallery:
    MAX_ROWS = 10_000

    def __init__(self, clean_features, groups, truth):
        shape = np.shape(clean_features)
        if len(shape) != 2 or not 0 < shape[0] <= self.MAX_ROWS or not shape[1]:
            raise ValueError('Expected a clean gallery with 1 to 10,000 rows and at least one feature')
        self.n = shape[0]
        self.clean = _unit(clean_features, shape)
        self.valid = self.clean.any(axis=1)
        if len(groups) != self.n or not all(isinstance(g, str) and g.strip() for g in groups):
            raise ValueError('Expected one non-empty manuscript per validation glyph')
        self.groups = np.unique(groups, return_inverse=True)[1]
        self.truth = np.array(truth)
        if self.truth.shape != (self.n,) or self.truth.dtype.kind not in 'iu' or (self.truth < -1).any():
            raise ValueError('Expected one class index or -1 per validation glyph')
        manuscripts = defaultdict(set)
        for label, group in zip(self.truth, self.groups):
            manuscripts[label].add(group)
        self.supported = sum(len(manuscripts[label]) > 1 for label in self.truth if label >= 0)

    def rank(self, query_features):
        """Use validation order to break ties. Zero vectors have no defined cosine."""
        query = _unit(query_features, self.clean.shape)
        indices = np.full(self.n, -1, dtype=np.int64)
        sims = np.zeros(self.n)
        for start in range(0, self.n, 256):
            part = slice(start, start + 256)
            cosine = query[part] @ self.clean.T
            cosine[self.groups[part, None] == self.groups[None, :]] = -np.inf
            cosine[:, ~self.valid] = -np.inf
            best = cosine.argmax(axis=1)
            values = cosine[np.arange(len(best)), best]
            found = np.isfinite(values) & query[part].any(axis=1)
            indices[part] = np.where(found, best, -1)
            sims[part] = np.where(found, values.clip(-1, 1), 0.)
        return indices, sims

    def score(self, indices):
        indices = np.asarray(indices)
        if (indices.shape != (self.n,) or indices.dtype.kind not in 'iu'
                or (indices < -1).any() or (indices >= self.n).any()):
            raise ValueError('Expected one valid neighbour index or -1 per glyph')
        keep = indices >= 0
        selected = indices[keep]
        if (self.groups[keep] == self.groups[selected]).any() or not self.valid[selected].all():
            raise ValueError('Ineligible gallery neighbour')
        hits = (self.truth[keep] >= 0) & (self.truth[keep] == self.truth[selected])
        return dict(top1=int(hits.sum()) / self.n if keep.any() else None,
                    supported=self.supported, n=self.n, eligible=int(keep.sum()))
