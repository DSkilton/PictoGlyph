"""Compatibility entrypoint for pictoglyphml.embeddings.eligible_embedding_queue."""
import sys
from pictoglyphml.embeddings import eligible_embedding_queue as implementation

if __name__ == '__main__':
    implementation.main()
else:
    sys.modules[__name__] = implementation
