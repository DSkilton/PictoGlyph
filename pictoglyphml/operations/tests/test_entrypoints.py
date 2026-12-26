import os
import subprocess
import sys
from pathlib import Path

import pytest


MODULES = tuple(path.stem for path in sorted(Path(__file__).resolve().parents[1].glob('*.py')) if path.name != '__init__.py')


@pytest.mark.parametrize('module', MODULES)
def test_help_is_read_only(module, tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PICTOGLYPH_RESEARCH_ROOT=str(tmp_path))
    result = subprocess.run([sys.executable, '-B', '-m', f'pictoglyphml.operations.{module}', '--help'], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout.lower()
    assert not list(tmp_path.iterdir())
