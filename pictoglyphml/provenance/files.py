import hashlib
import json
import math
import re
import stat
from decimal import Decimal
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{64}', value):
        raise ValueError('Expected a lowercase SHA-256 digest')
    return value


def encode(data) -> bytes:
    return (json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Repeated JSON field')
        result[key] = value
    return result


def _number(raw):
    value = float(raw)
    if not math.isfinite(value) or Decimal(str(value)) != Decimal(raw):
        raise ValueError('Unsafe JSON number')
    return value


def linked(path: Path) -> bool:
    if path.is_symlink():
        return True
    if hasattr(path, 'is_junction'):
        return path.is_junction()
    return bool(path.exists() and getattr(path.lstat(), 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def read(path: Path, limit: int = 8 << 20):
    if linked(path) or not path.is_file():
        raise ValueError('A required regular file is missing')
    with path.open('rb') as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError('Evidence file exceeds size limit')
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_object, parse_float=_number, parse_constant=_number)
    except (ValueError, RecursionError):
        raise ValueError('Expected valid UTF-8 JSON with distinct fields and finite numbers') from None
    return value, sha256(raw)


def write_bundle(directory: Path, files: dict[str, bytes]):
    directory.mkdir(mode=0o700)
    for name, content in {'.gitignore': b'*\n', **files}.items():
        with (directory / name).open('xb') as stream:
            stream.write(content)
