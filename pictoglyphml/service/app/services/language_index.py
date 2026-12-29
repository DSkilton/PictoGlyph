from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.schemas.language import LanguageCandidate
from app.services.language_embedding import DIMENSION, ImageSample, InvalidImage, read_sample


class NoNeighbours(ValueError):
    pass


@dataclass(frozen=True)
class LanguageIndex:
    vectors: np.ndarray
    language_ids: np.ndarray
    symbol_ids: np.ndarray
    digests: np.ndarray

    def __post_init__(self):
        count = len(self.symbol_ids)
        if not count or self.vectors.shape != (count, DIMENSION) or self.vectors.dtype != np.float32:
            raise ValueError("Invalid embedding dimensions or type")
        if not np.isfinite(self.vectors).all() or self.vectors.min() < 0 or self.vectors.max() > 1:
            raise ValueError("Invalid grayscale values")
        for ids in (self.symbol_ids, self.language_ids):
            if ids.shape != (count,) or ids.dtype != np.int64 or ids.min() < 1:
                raise ValueError("Invalid symbol or language identifiers")
        if self.digests.shape != (count,) or self.digests.dtype != np.dtype("U64"):
            raise ValueError("Invalid image digests")
        if len(np.unique(self.symbol_ids)) != count or len(np.unique(self.digests)) != count:
            raise ValueError("Duplicate symbols or images in language index")

    @classmethod
    def build(cls, rows: Iterable[tuple[int, int, str]], root: Path):
        symbols, labels, vectors = [], [], []
        by_digest = {}
        skipped = {"invalid": 0, "duplicate": 0}
        for symbol_id, language_id, path in rows:
            try:
                sample = read_sample(path, root)
            except (InvalidImage, FileNotFoundError):
                skipped["invalid"] += 1
                continue
            if sample.sha256 in by_digest:
                if by_digest[sample.sha256] != language_id:
                    raise ValueError(f"Conflicting language labels for duplicate image at symbol {symbol_id}")
                skipped["duplicate"] += 1
                continue
            by_digest[sample.sha256] = language_id
            symbols.append(symbol_id)
            labels.append(language_id)
            vectors.append(sample.vector)
        if not symbols:
            raise ValueError("No readable language-labelled symbols")
        return cls(np.stack(vectors), np.array(labels), np.array(symbols), np.array(list(by_digest))), skipped

    def rank(self, query: ImageSample, symbol_id: int | None, neighbours: int, top_k: int) -> list[LanguageCandidate]:
        eligible = self.digests != query.sha256
        if symbol_id is not None:
            eligible &= self.symbol_ids != symbol_id
        indices = np.flatnonzero(eligible)
        if not indices.size:
            raise NoNeighbours("No independent labelled neighbours available")

        delta = self.vectors - query.vector
        distances = np.sqrt(np.mean(delta * delta, axis=1, dtype=np.float64))
        order = np.lexsort((self.symbol_ids[indices], distances[indices]))
        votes = defaultdict(float)
        supporting = defaultdict(list)
        nearest = {}
        for index in indices[order[:neighbours]]:
            language_id = int(self.language_ids[index])
            distance = float(distances[index])
            supporting[language_id].append(int(self.symbol_ids[index]))
            votes[language_id] += 1 / max(distance, 1e-6)
            nearest.setdefault(language_id, distance)
        total = sum(votes.values())
        ranked = sorted(votes, key=lambda label: (-votes[label], nearest[label], label))
        return [LanguageCandidate(language_id=label, score=votes[label] / total, distance=nearest[label], symbol_ids=supporting[label])
                for label in ranked[:top_k]]
