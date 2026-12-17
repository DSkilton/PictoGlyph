"""Compatibility import for pictoglyphml.configuration.learning."""
import sys
from pictoglyphml.configuration import learning as implementation

sys.modules[__name__] = implementation
