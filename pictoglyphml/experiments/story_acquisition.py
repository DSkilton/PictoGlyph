"""Inspect configured source locations and invoke existing downloaders only for missing approved sources."""
import json, subprocess, sys
from pathlib import Path


def acquire(plan,root,repo,execute=False):
    root,repo=Path(root).resolve(),Path(repo).resolve(); result=[]
    for item in plan:
        ident=item['id']; expected=(root/item['expected']).resolve(); kind=item['downloader']
        if not expected.is_relative_to(root): raise ValueError('Source path outside root')
        if kind not in ('primary','additional'): raise ValueError('Unsupported downloader')
        # A nonempty file or directory is only a presence check, not integrity verification.
        present=expected.is_file() and expected.stat().st_size>0 or expected.is_dir() and any(expected.iterdir())
        row={'id':ident,'expected':str(expected),'status':'PRESENT_UNVERIFIED' if present else 'MISSING'}
        if not present and execute:
            if item.get('access_reviewed') is not True or not str(item.get('evidence','')).strip(): raise ValueError('Access review needed: '+ident)
            folder=repo/'pictoglyphml/datasets/acquisition'; args=['download','--ids',ident,'--root',str(root)] if kind=='primary' else ['--ids',ident,'--root',str(root),'--execute']; script='download_sources.py' if kind=='primary' else 'download_additional_sources.py'
            subprocess.run([sys.executable,str(folder/script),*args],cwd=folder,check=True); row['status']='DOWNLOAD_INVOKED_VERIFY_IN_AUDIT'
        result.append(row)
    return result
