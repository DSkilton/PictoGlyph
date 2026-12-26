from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .records import validate_release

FIELDS = ('material', 'region', 'period', 'representation')
METHODS = ('categorical', 'word', 'character', 'bpe', 'unigram', 'hybrid')


def norm(value):
    return ' '.join(unicodedata.normalize('NFC', value or '').split())


def pieces(text, method):
    return list(text) if method == 'character' else re.findall(r'\w+|[^\w\s]', text, flags=re.UNICODE)


class MetadataTokenizer:
    def __init__(self, method, vocab_size=256, max_length=128, include_description=False):
        if method not in METHODS or vocab_size < 8 or max_length < 1:
            raise ValueError('Invalid tokenizer configuration')
        self.method, self.vocab_size, self.max_length = method, vocab_size, max_length
        self.include_description = include_description
        self.state = None
        self._processor = None

    def _text(self, metadata):
        if self.method == 'hybrid':
            return norm(metadata.reviewed_description) if self.include_description else ''
        fields = [f'{key}={norm(getattr(metadata, key)) or "[MISSING]"}' for key in FIELDS]
        if self.include_description and metadata.reviewed_description:
            fields.append('description=' + norm(metadata.reviewed_description))
        return ' ; '.join(fields)

    def fit(self, records):
        records = list(records)
        self._processor = None
        self.state = None
        validate_release(records)
        train = sorted((r for r in records if r.partition == 'train'), key=lambda r: r.observation_id)
        categories = {key: {v: i + 2 for i, v in enumerate(sorted({norm(getattr(r.metadata, key)) for r in train} - {''}))} for key in FIELDS}
        corpus = [self._text(r.metadata) for r in train]
        state = {'schema_version': 1, 'method': self.method, 'vocab_size': self.vocab_size, 'max_length': self.max_length, 'include_description': self.include_description, 'categories': categories, 'training_sha256': hashlib.sha256('\n'.join(r.to_json() for r in train).encode()).hexdigest(), 'vocabulary': {}, 'sentencepiece': None}
        if self.method in ('word', 'character'):
            counts = Counter(p for t in corpus for p in pieces(t, self.method))
            state['vocabulary'] = {p: i + 2 for i, (p, _) in enumerate(sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:self.vocab_size-2])}
        if self.method in ('bpe', 'unigram', 'hybrid') and any(corpus):
            import sentencepiece as spm
            output = io.BytesIO()
            spm.SentencePieceTrainer.train(sentence_iterator=iter(t for t in corpus if t), model_writer=output, model_type='unigram' if self.method == 'unigram' else 'bpe', vocab_size=self.vocab_size, hard_vocab_limit=False, pad_id=0, unk_id=1, bos_id=-1, eos_id=-1, shuffle_input_sentence=False, num_threads=1, normalization_rule_name='identity', minloglevel=2)
            proto = output.getvalue()
            state['sentencepiece'] = base64.b64encode(proto).decode('ascii')
            self._processor = spm.SentencePieceProcessor(model_proto=proto)
        self.state = state
        return self

    @property
    def text_vocab_size(self):
        self._require_fit()
        return self._processor.get_piece_size() if self._processor else len(self.state['vocabulary']) + 2

    @property
    def category_sizes(self):
        self._require_fit()
        return [len(self.state['categories'][k]) + 2 for k in FIELDS] if self.method in ('categorical', 'hybrid') else []

    def _require_fit(self):
        if self.state is None:
            raise RuntimeError('Tokenizer not fitted')

    def encode(self, metadata):
        self._require_fit()
        cat = []
        if self.method in ('categorical', 'hybrid'):
            for key in FIELDS:
                value = norm(getattr(metadata, key))
                cat.append(self.state['categories'][key].get(value, 1) if value else 0)
        text = self._text(metadata)
        ids = []
        if self._processor:
            ids = self._processor.encode(text, out_type=int)
        elif self.method in ('word', 'character'):
            ids = [self.state['vocabulary'].get(p, 1) for p in pieces(text, self.method)]
        clipped = ids[:self.max_length]
        dates = [metadata.date_start, metadata.date_end]
        return {'categories': cat, 'tokens': clipped + [0] * (self.max_length-len(clipped)), 'mask': [True]*len(clipped) + [False]*(self.max_length-len(clipped)), 'dates': [0.0 if x is None else x/1000.0 for x in dates], 'date_present': [float(x is not None) for x in dates], 'truncated': len(ids) > self.max_length}

    def save(self, path):
        self._require_fit()
        path = Path(path)
        payload = json.dumps(self.state, sort_keys=True, ensure_ascii=False, allow_nan=False)
        envelope = {'sha256': hashlib.sha256(payload.encode()).hexdigest(), 'payload': self.state}
        temp = path.with_suffix(path.suffix + '.tmp')
        temp.write_text(json.dumps(envelope, ensure_ascii=False, sort_keys=True), encoding='utf-8')
        temp.replace(path)

    @classmethod
    def load(cls, path):
        envelope = json.loads(Path(path).read_text(encoding='utf-8'))
        s = envelope['payload']
        payload = json.dumps(s, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if hashlib.sha256(payload.encode()).hexdigest() != envelope['sha256'] or s['schema_version'] != 1:
            raise ValueError('Invalid tokenizer hash or schema version')
        obj = cls(s['method'], s['vocab_size'], s['max_length'], s['include_description'])
        obj.state = s
        if s['sentencepiece']:
            import sentencepiece as spm
            obj._processor = spm.SentencePieceProcessor(model_proto=base64.b64decode(s['sentencepiece'], validate=True))
        return obj
