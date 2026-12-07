"""Check that incremental processing leaves the original inventory intact."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pictoglyphml.experiments.incremental_image_validation import validate, load_preparation
from pictoglyphml.experiments.inventory_common import digest, inventory


class IncrementalTests(unittest.TestCase):
    def test_delta(self):
        """New and changed files overlay matching IDs; originals remain unchanged."""
        import os
        script = os.environ.get('PICTOGLYPH_PREPARATION_SCRIPT')
        if not script: self.skipTest('Set PICTOGLYPH_PREPARATION_SCRIPT to the original local preparation script')
        script=Path(script); prep=load_preparation(script)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); root=base/'data'; scope=root/'scripts'/'sample';scope.mkdir(parents=True); (base/'baseline').mkdir()
            dbpath=base/'baseline'/'preparation.sqlite3'
            for name in ('same','changed'):
                Image.new('RGB',(32,32),'white').save(scope/f'{name}.png')
            with sqlite3.connect(dbpath) as db:
                db.executescript(prep.SCHEMA)
                db.execute('INSERT INTO settings VALUES (?,?)',('configuration',json.dumps([str(root),'','','',prep.ALGORITHM,prep.pillow_version,prep.np.__version__,100000])))
                for p in scope.glob('*.png'):prep.process_image(db,p,'loose:'+p.relative_to(root).as_posix(),'scripts/sample',100000)
            old=digest(dbpath)
            Image.new('RGB',(35,35),'black').save(scope/'changed.png');Image.new('RGB',(40,40),'red').save(scope/'new.png')
            out=base/'delta';summary=validate(root,'scripts/sample',dbpath,script,out)
            self.assertEqual(summary['counts']['baseline_unchanged'],1);self.assertEqual(summary['counts']['changed'],1);self.assertEqual(summary['counts']['new'],1)
            self.assertEqual(digest(dbpath),old)
            with inventory(dbpath,out/'delta.sqlite3') as (conn,_):
                self.assertEqual(conn.execute('SELECT count(*) FROM inventory_images').fetchone()[0],3)
                self.assertEqual(conn.execute("SELECT width FROM inventory_images WHERE id LIKE '%changed.png'").fetchone()[0],35)
            second=validate(root,'scripts/sample',dbpath,script,base/'delta2',out/'delta.sqlite3')
            self.assertEqual(second['counts']['previous_reused'],2)


if __name__=='__main__':unittest.main()
