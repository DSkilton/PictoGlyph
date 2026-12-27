"""Read ordered Unicode signs in complete single-line sentences from the AES tomb texts."""
from collections import defaultdict
import json
import re

SIGNS = re.compile(r'(?:&#x13[0-4][a-f0-9]{2};)+')
UNCERTAIN = re.compile(r'[〈〉⸢⸣\[\]?⸮{}!]')


def _sentence(words):
    if not words or any(not w.get('hiero_unicode') for w in words):
        return ()
    signs = []
    for position, word in enumerate(words, 1):
        if word.get('zaehler') != str(position):
            raise ValueError('Nonconsecutive AES word positions')
        encoded = word['hiero_unicode']
        if not SIGNS.fullmatch(encoded) or len(word['hiero'].split('-')) != encoded.count(';'):
            raise ValueError('Incomplete AES hieroglyphic encoding')
        signs.extend(chr(int(code[3:], 16)) for code in encoded[:-1].split(';'))
    if any(not 0x13000 <= ord(sign) <= 0x1342e for sign in signs):
        raise ValueError('Expected Egyptian hieroglyphic signs')
    lines = {w.get('lineCount', '').strip() for w in words}
    if '' in lines or len(lines) != 1 or any(UNCERTAIN.search(w['written_form']) for w in words):
        return ()
    return tuple(signs)


def load(path):
    owners = defaultdict(set)
    for record in json.loads(path.read_bytes()).values():
        if record['corpus'] != 'bbawgrabinschriften' or not re.fullmatch('[A-Z2-7]{26}', record['text']):
            raise ValueError('Expected AES tomb text ID')
        sequence = _sentence(record['token'])
        if sequence:
            owners[sequence].add(record['text'])
    grouped = defaultdict(list)
    for sequence, parents in owners.items():
        if len(parents) == 1:
            grouped[next(iter(parents))].append(list(sequence))
    return [(parent, runs, None) for parent, runs in sorted(grouped.items())]
