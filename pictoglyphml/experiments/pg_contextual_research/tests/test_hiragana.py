import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pictoglyphml.experiments.pg_contextual_research import hiragana


def image(i, book, variant, part):
    digest = hashlib.sha256(bytes([i])).hexdigest()
    return dict(id='classical-hiragana:' + digest, image_path=f'{i}.jpg', sha256=digest, label='classical-hiragana:' + variant,
                group='classical-hiragana:' + str(book), partition=part, training_approved='true',
                sound_unicode='U+3042', variant_unicode=variant, source_url=hiragana.SOURCE)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HiraganaTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.manifest = Path(directory.name) / 'manifest.csv'
        self.context = self.manifest.with_name('context-approved.csv')
        self.images = [image(1, 1, 'U+1B002', 'train'), image(2, 1, 'U+1B002', 'train'),
                       image(3, 2, 'U+3042', 'validation'), image(4, 3, 'U+3044', 'test')]
        self.records = [dict(id=r['id'], sha256=r['sha256'], material='', representation='printed_text', region='unknown',
                             period='Edo', date_start='1834', date_end='1834', reviewer='fixture', evidence='catalogue')
                        for r in self.images[:-1]]
        self.records[2].update(date_start='uncertain', date_end='')

    def prepare(self):
        pins = patch.multiple(hiragana, RELEASE_SHA=write_csv(self.manifest, self.images), CONTEXT_SHA=write_csv(self.context, self.records))
        pins.start()
        self.addCleanup(pins.stop)

    def test_variant_counts_edition_and_unknown_values(self):
        self.prepare()
        a, b = hiragana.load(self.manifest, self.context)
        self.assertEqual(a['tokens'], [chr(0x1B002)] * 2)
        self.assertFalse(a['ordered'])
        self.assertEqual((a['date_min'], a['date_max'], a['date_basis']), (1834, 1834, 'catalogue_edition_date'))
        self.assertEqual((a['evidence'], a['region']), ('catalogue', ''))
        self.assertEqual((b['date_min'], b['date_max']), (None, None))
        self.assertEqual(b['split'], 'validation')

    def test_no_metadata_for_whole_manuscript(self):
        self.records.pop()
        self.prepare()
        _, b = hiragana.load(self.manifest, self.context)
        self.assertEqual((b['evidence'], b['date_min'], b['date_max']), ('', None, None))

    def test_reject_held_out_context(self):
        self.records[0].update(id=self.images[-1]['id'], sha256=self.images[-1]['sha256'])
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'reserved'):
            hiragana.load(self.manifest, self.context)

    def test_review_required(self):
        self.records[0]['evidence'] = 'unknown'
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'review evidence'):
            hiragana.load(self.manifest, self.context)

    def test_reject_group_conflict(self):
        self.records[1]['date_end'] = '1835'
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            hiragana.load(self.manifest, self.context)

    def test_mismatched_context(self):
        self.records[1]['sha256'] = self.records[0]['sha256']
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'mismatched'):
            hiragana.load(self.manifest, self.context)

    def test_pins(self):
        self.prepare()
        self.context.write_bytes(self.context.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            hiragana.load(self.manifest, self.context)
