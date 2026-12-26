import hashlib
import csv
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from pictoglyphml.preprocessing.image_processing import connect, seed, process


def test_process_loose_zip(tmp_path):
    p = tmp_path/'a.png'
    Image.new('RGB',(4,5),'red').save(p)
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    with ZipFile(tmp_path/'a.zip','w') as z:
        z.writestr('a.png',data)
    a = process(tmp_path, (sha,'a.png','',len(data)))
    b = process(tmp_path, (sha,'a.zip','a.png',len(data)))
    assert a == b and a[:4] == ('PROCESSED',4,5,'RGB')
    assert process(tmp_path, ('0'*64,'a.png','',len(data)))[0] == 'DEFERRED'


def test_seed_excludes_reserved_indexed_and_duplicates(tmp_path):
    inventory = tmp_path/'inventory.csv'
    fields = ['collection','path','member','bytes','status','sha256','indexed_profiles']
    rows = [('c','a.png','',10,'hashed_image','a'*64,''),('c','b.png','',10,'hashed_image','a'*64,''),('c','c.png','',10,'hashed_image','b'*64,'known'),('c','d.png','',10,'hashed_image','b'*64,''),('c','test/e.png','',10,'hashed_image','c'*64,''),('c','f.tar','a.png',10,'hashed_image','d'*64,''),('c','g.png','',10,'hashed_image','e'*64,'')]
    with inventory.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields);w.writerows(rows)
    with connect(tmp_path/'queue.sqlite3') as db:
        db.execute('INSERT INTO excluded VALUES (?)',('e'*64,))
        seed(db,inventory)
        assert db.execute('SELECT sha FROM images').fetchall() == [('a'*64,)]
        seed(db,inventory)
        assert db.execute('SELECT count(*) FROM images').fetchone() == (1,)
