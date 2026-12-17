"""Compatibility entrypoint for pictoglyphml.embeddings.observation_embeddings."""
import sys
from pictoglyphml.embeddings import observation_embeddings as implementation

if __name__ == '__main__':
    implementation.main()
else:
    sys.modules[__name__] = implementation
