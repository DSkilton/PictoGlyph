"""Compatibility import for pictoglyphml.configuration.ingestion."""
import sys
from pictoglyphml.configuration import ingestion as implementation

sys.modules[__name__] = implementation
