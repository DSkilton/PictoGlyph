import json
from pathlib import Path
import tempfile
import unittest

from pictoglyphml.experiments.pg_discovery_research import egypt


def word(position=1, **changes):
    base = dict(zaehler=str(position), lineCount='1', written_form='opaque', mdc='not a sign',
                hiero='M16-M17-M17', hiero_unicode='&#x131c9;&#x131cb;&#x131cb;')
    return dict(base, **changes)


def record(text, *words):
    return dict(text=text*26, corpus='bbawgrabinschriften', token=words)


class EgyptTests(unittest.TestCase):
    def parse(self, *sentences):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sample.json'
            path.write_text(json.dumps(dict(enumerate(sentences))), encoding='utf-8')
            return egypt.load(path)

    def test_only_explicit_signs_in_single_line_complete_sentences(self):
        signs = list('\U000131c9\U000131cb\U000131cb')
        samples = [record('A', word(), word(2, lineCount=' 1')), record('A', word()),
                   record('B', word(), word(2, lineCount='2')), record('B', word(lineCount='')),
                   record('C', word(written_form='[?]')), record('D', word(), word(2, hiero_unicode=''), word(3))]
        self.assertEqual(self.parse(*samples), [('A'*26, [signs+signs, signs], None)])

    def test_distinct_owners_remove_all_copies_of_a_shared_sentence(self):
        a = record('A', word())
        b = record('B', word(written_form='unrelated', mdc='changed'))
        self.assertEqual(len(self.parse(a, a)[0][1]), 1)
        self.assertEqual(self.parse(a, b), [])
        self.assertEqual(self.parse(b, a), [])

    def test_reject_unordered_tokens_or_invalid_encoding_and_parent(self):
        for sample in [record('A', word(2)), record('A', word(hiero_unicode='M16-M17-M17')),
                       record('A', word(hiero='M16')), record('A', word(hiero='A', hiero_unicode='&#x13430;')),
                       record('9', word()), dict(record('B', word()), corpus='other')]:
            with self.assertRaises(ValueError):
                self.parse(sample)
