import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def serial(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
