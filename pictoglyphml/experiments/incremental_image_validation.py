"""Validate new loose images with the original preparation implementation."""
import argparse
import importlib.util
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pictoglyphml.experiments.inventory_common import ROOT, PREPARATION, digest, stamp, readonly, new_output, finish, write_csv


def load_preparation(path):
    """Load the trusted local preparation script selected by the researcher."""
    spec = importlib.util.spec_from_file_location('local_preparation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate(root, scope, database, script, output, previous=None):
    """Build a separate overlay with new and changed image records only."""
    from pictoglyphml.experiments.visualisation_charts import FigureCollection
    prep = load_preparation(script)
    root = prep.checked_path(root)
    scope = prep.relative_path(root, scope)
    if not scope.is_dir() or not scope.is_relative_to(root):
        raise ValueError('Scope must be a directory within the dataset root')
    script_hash = digest(script)
    baseline_stamp = stamp(database)
    with closing(readonly(database)) as base:
        config = json.loads(base.execute("SELECT value FROM settings WHERE key='configuration'").fetchone()[0])
        if config[0] != str(root) or config[4:7] != [prep.ALGORITHM, prep.pillow_version, prep.np.__version__]:
            raise ValueError('Original root, hash algorithm or library versions differ; do not mix inventories')
        if Path(str(database)+'-wal').exists() and Path(str(database)+'-wal').stat().st_size:
            raise ValueError('Preparation database has an active WAL')
        base.execute('BEGIN')
        output = new_output(output, root, database, previous, script)
        old = readonly(previous) if previous else None
        try:
            if old:
                old_config = dict(old.execute('SELECT key,value FROM settings'))
                if json.loads(old_config['baseline_stamp']) != baseline_stamp or old_config['scope'] != str(scope) or old_config['script_sha256'] != script_hash:
                    raise ValueError('Previous delta has different baseline, scope or implementation')
            counts = dict(visited=0, baseline_unchanged=0, previous_reused=0, new=0, changed=0, errors=0)
            with closing(sqlite3.connect(output/'delta.sqlite3')) as db, db:
                db.executescript(prep.SCHEMA)
                db.executemany('INSERT INTO settings VALUES (?,?)', [('baseline_stamp',json.dumps(baseline_stamp)),('scope',str(scope)),('script_sha256',script_hash),('configuration',json.dumps(config))])
                for path in prep.walk_files(scope):
                    if path.suffix.lower() not in prep.RASTER:
                        continue
                    rel = path.relative_to(root).as_posix()
                    key = 'loose:'+rel
                    counts['visited'] += 1
                    try:
                        sig = prep.signature(path)
                        prior = base.execute('SELECT signature,sha256 FROM images WHERE id=?',(key,)).fetchone()
                        if prior and prior[0] == sig:
                            counts['baseline_unchanged'] += 1
                            continue
                        cached = old.execute('SELECT * FROM images WHERE id=? AND signature=? AND status IN (\'VALID\',\'VALID_FIRST_FRAME\')',(key,sig)).fetchone() if old else None
                        if cached:
                            db.execute('INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',cached)
                            counts['previous_reused'] += 1
                        else:
                            prep.process_image(db,path,key,prep.source_of(rel),int(config[7]))
                        counts['changed' if prior else 'new'] += 1
                        if prep.signature(path) != sig:
                            db.execute("UPDATE images SET status='REVIEW_REQUIRED',sha256=NULL,phash=NULL,detail='File changed during scan' WHERE id=?",(key,))
                    except (OSError,ValueError) as exc:
                        counts['errors'] += 1
                        prep.issue(db,key,str(exc))
                        db.execute('INSERT OR REPLACE INTO images VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',(key,prep.source_of(rel),str(path),'ERROR',None,None,None,None,None,None,None,'REVIEW_REQUIRED',str(exc)))
                    if counts['visited'] % 500 == 0:
                        db.commit()
                        print(f"Visited {counts['visited']:,} loose images",flush=True)
                status = dict(db.execute('SELECT status,count(*) FROM images GROUP BY status'))
                write_csv(output/'validation.csv',['source','status','records'],db.execute('SELECT source,status,count(*) FROM images GROUP BY source,status'))
                write_csv(output/'review.csv',['id','location','detail'],db.execute("SELECT id,location,detail FROM images WHERE status='REVIEW_REQUIRED'"))
                write_csv(output/'issues.csv',['location','detail'],db.execute('SELECT location,detail FROM issues'))
            if stamp(database) != baseline_stamp or digest(script) != script_hash:
                raise ValueError('Baseline or script changed during scan')
        finally:
            if old:
                old.close()
    figures = FigureCollection(output)
    labels = ['Baseline unchanged','New','Changed']
    figures.bars('incremental_counts','Incremental loose-image scan',labels,{'Records':[counts['baseline_unchanged'],counts['new'],counts['changed']]})
    figures.bars('validation_status','New and changed validation results',list(status),{'Records':list(status.values())})
    return finish(output,figures,'Incremental image validation',['Original preparation database and images are untouched. Missing baseline paths are not removed or checked by this scan.','Run after acquisition stops; only loose raster files in the selected scope are included. Validity is not label or rights approval.'],dict(counts=counts,status=status,baseline=baseline_stamp,scope=str(scope),algorithm=prep.ALGORITHM,preparation_script_sha256=script_hash))


def main():
    """Run an explicit incremental validation scan."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--scope',required=True,help='Relative folder of new loose images; acquisition must be stopped')
    p.add_argument('--database',type=Path,default=PREPARATION/'preparation.sqlite3')
    p.add_argument('--preparation-script',type=Path,required=True)
    p.add_argument('--previous',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    validate(a.root,a.scope,a.database,a.preparation_script,a.output,a.previous)


if __name__=='__main__':
    main()
