from abc import ABC, abstractmethod
from math import fsum, hypot, isfinite
from collections.abc import Sequence


class SimilarityStrategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def calculate(self, fist: Sequence[float], second: Sequence[float]) -> float:
        raise NotImplementedError


class CosineSimilarityStrategy(SimilarityStrategy):
    @property
    def name(self) -> str:
        return "COSINE_SIMILARITY"


    @staticmethod
    def normalize(vector: Sequence[float]) -> tuple[float, ...]:
        if not vector or not all(isfinite(value) for value in vector):
            raise ValueError("Embedding must be non empty and finite")

        scale = max(abs(value) for value in vector)

        if scale == 0:
            raise ValueError("Cannot normalize a zero vector")

        scaled = tuple(value / scale for value in vector)
        magnitude = hypot(*scaled)

        return tuple(value / magnitude for value in scaled)


    def calculate(self, first: Sequence[float], second: Sequence[float]) -> float:
        if len(first) != len(second):
            raise ValueError("Embedding dimensions must match")

        score = fsum(a * b for a, b in zip(self.normalize(first), self.normalize(second)))

        return max(-1.0, min(1.0, score))        
            