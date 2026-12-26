"""Validate already-normalised exploratory image vectors without changing them."""
import numpy as np
from pictoglyphml.configuration.ingestion import EMBEDDING_NORMALISATION_TOLERANCE


def valid_unit_vectors(vectors, rows, dimension=None):
    if vectors.ndim != 2 or len(vectors) != rows:
        return False
    if dimension is not None and vectors.shape[1] != dimension:
        return False
    return bool(np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=EMBEDDING_NORMALISATION_TOLERANCE))
