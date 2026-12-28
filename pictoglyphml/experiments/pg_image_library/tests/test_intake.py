import csv
import io
import json
import sqlite3
import tarfile
import unittest
import zipfile
from argparse import Namespace
from contextlib import closing, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from pictoglyphml.experiments.pg_extended_research.common import sha
from pictoglyphml.experiments.pg_image_library import intake
from pictoglyphml.experiments.pg_spatial_research import library as original


def png(ink, width=12, opacity=0):
    stream = io.BytesIO()
    image = Image.new('RGBA', (width, 15), (0, 0, 0, opacity))
    image.putpixel((1, 2), ink)
    image.save(stream, format='PNG')
    return stream.getvalue()


class IntakeTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.library = self.root / 'post-submission' / 'library-preparation'
        self.out = self.root / 'audit'
        self.data = self.root / 'images'
        self.inputs = self.root / 'inputs'
        self.experiments = self.root / 'experiments'
        for folder in (self.out, self.data, self.inputs, self.experiments):
            folder.mkdir()
        self.inventory = self.inputs / 'inventory.csv'
        self.review = self.inputs / 'review.csv'
        self.protected = self.inputs / 'protected.csv'

    def historical_index(self, run_qa=True):
        alpha = png((0, 0, 0, 255))
        narrow = png((2, 2, 2, 255), opacity=255)
        normal = png((255, 255, 255, 255))
        excluded = png((255, 255, 255, 255), 3)
        self.protected.write_text('sha256\n' + sha256(b'protected').hexdigest() + '\n')
        self.review.write_text('path,training_approved,inference_approved,review_required\nglyphs.zip,false,false,split\n')
        with zipfile.ZipFile(self.data / 'glyphs.zip', 'w') as archive:
            archive.writestr('a.png', alpha)
        with tarfile.open(self.data / 'glyphs.tar.gz', 'w:gz') as archive:
            for name, raw in (('narrow.png', narrow), ('excluded.png', excluded)):
                entry = tarfile.TarInfo(name)
                entry.size = len(raw)
                archive.addfile(entry, io.BytesIO(raw))
        (self.data / 'corrupt.png').write_bytes(b'broken')
        (self.data / 'normal.png').write_bytes(normal)
        with self.inventory.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(('collection', 'path', 'member', 'kind', 'bytes', 'status', 'sha256'))
            for path, member, raw in [('glyphs.zip', 'a.png', alpha), ('glyphs.tar.gz', 'excluded.png', excluded),
                                      ('glyphs.tar.gz', 'narrow.png', narrow), ('corrupt.png', '', b'broken'),
                                      ('normal.png', '', normal), ('alias.png', '', normal), ('test/x.png', '', b'held'),
                                      ('copy.png', '', b'held'), ('protected.png', '', b'protected'), ('../x.png', '', b'escape')]:
                writer.writerow(('sample', path, member, 'image', len(raw), 'hashed_image', sha256(raw).hexdigest()))
        args = Namespace(output=self.library, data_root=self.data, inventory=self.inventory, inventory_sha256=sha(self.inventory),
                         source_review=(self.review, sha(self.review)), protected=[(self.protected, sha(self.protected))],
                         protected_jsonl=[], resume=False, limit=None)
        with redirect_stdout(io.StringIO()):
            original.create(args)
            if run_qa:
                original.qa(args)

    def test_december_schema_and_recovery(self):
        self.historical_index()
        before = sha(self.library / 'library.sqlite3')
        report = intake.audit(self.library, self.out)
        self.assertEqual(sha(self.library / 'library.sqlite3'), before)
        self.assertEqual(report, json.loads((self.out / 'intake.json').read_text()))
        self.assertEqual((report['candidates'], report['occurrences'], report['protected_occurrences']), (5, 10, 3))
        self.assertEqual((report['blocked'], report['aliases'], report['qa_pass'], report['qa_pending']), (1, 1, 1, 0))
        self.assertFalse(report['reserved_test_evaluated'] or report['grants_training'])
        self.assertEqual(report['qa_flags'], dict(DECODE_ERROR=1, SIZE_EXCLUDED=1, LOW_CONTRAST=2))
        self.assertEqual(report['recovery'], dict(REVIEW_RECOVERED=2, DECODE_ERROR=1, SIZE_EXCLUDED=1))
        rows = list(original.records(self.out / 'recovery.csv'))
        self.assertEqual({r['recipe'] for r in rows}, {'', 'greyscale_stretch', 'flatten_white'})
        self.assertNotIn('test/x.png', {r['path'] for r in rows})
        inventory, = original.records(self.out / 'inventory.csv')
        self.assertEqual(inventory['recovery_candidates'], '2')
        with self.assertRaises(FileExistsError):
            intake.audit(self.library, self.out)

    def test_changed_image_and_symbolic_link(self):
        self.historical_index()
        (self.data / 'corrupt.png').write_bytes(b'edited')
        source = self.data / 'glyphs.zip'
        source.rename(self.root / source.name)
        source.symlink_to(self.root / source.name)
        result = intake.audit(self.library, self.out)['recovery']
        self.assertEqual(result['HASH_MISMATCH'], 1)
        self.assertEqual(result['UNREADABLE_LOCATOR'], 1)

    def test_no_qa_and_historic_local_scope_dont_grant_training(self):
        self.historical_index(run_qa=False)
        queue = self.experiments / intake.BULK
        queue.mkdir()
        registry = queue / 'registry.json'
        entry = dict(path='glyphs.zip', sha256=sha(self.data / 'glyphs.zip'), decision='APPROVED_LOCAL',
                     scope_reviewed=True, allowed_member_prefixes=['train/'], excluded_member_prefixes=['test/'])
        registry.write_text(json.dumps(dict(entries=[entry])))
        with closing(sqlite3.connect(queue / 'jobs.sqlite3')) as db, db:
            db.executescript('CREATE TABLE registry(path,sha256); CREATE TABLE job(path,state,records);')
            db.execute('INSERT INTO registry VALUES (?,?)', (str(registry), sha(registry)))
            db.execute('INSERT INTO job VALUES (?,?,?)', ('glyphs.zip', 'COMPLETE', 3))
        result = intake.audit(self.library, self.out, recover=False)
        self.assertEqual((result['qa_pending'], result['bulk_sources']), (5, 1))
        source, = original.records(self.out / 'eligibility.csv')
        self.assertEqual((source['ledger_training'], source['ledger_inference']), ('false', 'false'))
        self.assertEqual(source['prior_local_scope'], '["train/"]')
        self.assertEqual(source['saved_vectors'], '3')
        self.assertFalse(result['grants_training'])

    def test_unfinished_writer_and_ledger_tampering_rejected(self):
        self.historical_index()
        wal = self.library / 'library.sqlite3-wal'
        wal.write_bytes(b'active')
        with self.assertRaisesRegex(ValueError, 'active writer'):
            intake.audit(self.library, self.out)
        wal.unlink()
        self.review.write_text('')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            intake.audit(self.library, self.out)

    def vector(self, name, *, invalid=False, partition='train', hardware='A'):
        folder = self.experiments / name
        folder.mkdir()
        path = folder / 'queue.sqlite3'
        profile = dict.fromkeys(intake.PROFILE_FIELDS, 'test')
        profile.update(model='google/siglip2-base-patch16-naflex', revision='b53b807d3a2d5e2b3911292f2d69e5341cdc064c',
                       encoder_sha256='c' * 64, hardware=hardware)
        source = dict(path='raw.zip', sha256='f' * 64, decision='APPROVED_LOCAL')
        protocol = dict(profile=profile, source=source, training_approved=False)
        row = dict(path=source['path'], image_sha256='a' * 64, container_sha256=source['sha256'],
                   training_approved=False, source_partition=partition, partition='unassigned',
                   rights_status='LOCAL_INFERENCE_ONLY', canonical_observation=False)
        vector = np.zeros(768, dtype='<f4')
        vector[0] = np.nan if invalid else 1.0
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript('CREATE TABLE config(id,value); CREATE TABLE records(sha TEXT PRIMARY KEY,metadata,vector);')
            db.execute('INSERT INTO config VALUES(1, ?)', (json.dumps(protocol),))
            db.execute('INSERT INTO records VALUES(?,?,?)', (row['image_sha256'], json.dumps(row), vector.tobytes()))
        skipped = folder / 'skipped-images.csv'
        skipped.write_text('member\n')
        summary = dict(profile=profile, records=1, status=intake.BULK_STATUS, queue_sha256=sha(path), source=source['path'],
                       skipped_images_sha256=sha(skipped), protocol_sha256=intake._fingerprint(protocol),
                       test_evaluated=False, training_approved=False, retrieval_approved=False)
        (folder / 'summary.json').write_text(json.dumps(summary))
        return path

    def test_vector_provenance_and_exact_profile(self):
        a = self.vector('a')
        b = self.vector('b')
        c = self.vector('c', hardware='B')
        self.vector('bad', invalid=True)
        self.vector('testimage', partition='test')
        self.vector('changed').write_bytes(b'edited')
        report = intake.inspect_vectors(self.library, self.out)
        self.assertEqual(list(report['matching_ready_profiles'].values()), [[str(a), str(b)], [str(c)]])
        self.assertEqual(len(report['issues']), 3)
        self.assertEqual(report['sources'][0]['sha256'], sha(a))
        self.assertFalse(report['grants_training'] or report['grants_retrieval'])

    def test_historical_snapshot_has_no_matching_status(self):
        source = self.vector('example')
        database = source.with_name('embeddings.sqlite')
        source.rename(database)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute('ALTER TABLE config RENAME TO protocol')
            protocol = json.loads(db.execute('SELECT value FROM protocol').fetchone()[0])
        summary = dict(status='EXPLORATORY_ARCHIVE_IMAGE_EMBEDDINGS', protocol=protocol, training_approved=False, records=1)
        database.with_name('summary.json').write_text(json.dumps(summary))
        report = intake.inspect_vectors(self.library, self.out)
        self.assertEqual(report['sources'][0]['status'], 'snapshot_only')
        self.assertFalse(report['matching_ready_profiles'])

    def test_tampered_locator_and_flat_images(self):
        self.historical_index()
        with closing(sqlite3.connect(self.library / 'library.sqlite3')) as db, db:
            db.execute("UPDATE occurrences SET blocked=1 WHERE path='glyphs.zip'")
        with self.assertRaisesRegex(ValueError, 'Unsafe candidate'):
            intake.audit(self.library, self.out)
        flat = png((0, 0, 0, 0))
        self.assertEqual(intake._preview(flat, sha256(flat).hexdigest()), ('FLAT', '', ''))
