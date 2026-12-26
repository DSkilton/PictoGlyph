import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from pictoglyphml.training.visual_research.audit import audit
from pictoglyphml.training.visual_research.data import load_release, sha256
from pictoglyphml.training.visual_research.train import parser, run


def make_release(root):
    root.mkdir()
    rows = []
    for part_i, part in enumerate(('train','validation','test')):
        for label in ('A','B'):
            for material in ('stone','papyrus'):
                i=len(rows)
                img = Image.new('RGB',(36,36),(210+i,190,150) if material=='stone' else (255,240-i,220))
                draw = ImageDraw.Draw(img)
                if label=='A': draw.rectangle((8,8,26,26),outline='black',width=3)
                else: draw.ellipse((8,8,26,26),outline='black',width=3)
                path=root/f'{i}.png'; img.save(path)
                rows.append(dict(id=str(i),image_path=path.name,sha256=sha256(path),label=label,group=f'doc-{part_i}',partition=part,material=material,representation='synthetic',training_approved='true'))
    manifest=root/'release.csv'
    write_manifest(manifest,rows)
    return manifest,rows


def write_manifest(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def test_release_rejects_unapproved_and_leakage(tmp_path):
    root=tmp_path/'data'; manifest,rows=make_release(root)
    assert len(load_release(manifest,root,sha256(manifest)))==12
    rows[0]['training_approved']='false'; write_manifest(manifest,rows)
    with pytest.raises(ValueError,match='Unapproved'): load_release(manifest,root,sha256(manifest))
    rows[0]['training_approved']='true'; rows[0]['group']=rows[4]['group']; write_manifest(manifest,rows)
    with pytest.raises(ValueError,match='Group leakage'): load_release(manifest,root,sha256(manifest))
    with pytest.raises(ValueError,match='checksum'): load_release(manifest,root,'0'*64)


def test_audit_sign_vs_material(tmp_path):
    manifest,rows=make_release(tmp_path/'data')
    sign=np.array([[1,0] if r['label']=='A' else [0,1] for r in rows])
    material=np.array([[1,0] if r['material']=='stone' else [0,1] for r in rows])
    a,_,_=audit(rows,sign); b,_,_=audit(rows,material)
    assert a['paired_cross_material_margin']==1
    assert b['paired_cross_material_margin']==-1
    assert a['cross_material_top_1']==1
    assert a['queries']==4
    with pytest.raises(ValueError,match='Zero-norm'): audit(rows,np.zeros((12,2)))


def test_train_and_resume_matches_uninterrupted(tmp_path):
    root=tmp_path/'data'; manifest,rows=make_release(root)
    common=['--manifest',str(manifest),'--image-root',str(root),'--release-sha256',sha256(manifest),'--size','32','--batch-size','2','--cpu-threads','1','--embedding-dim','8']
    a,b=tmp_path/'a',tmp_path/'b'
    assert run(parser().parse_args(common+['--output',str(a),'--epochs','1']))=='COMPLETED'
    assert run(parser().parse_args(common+['--output',str(a),'--epochs','2','--resume']))=='COMPLETED'
    assert run(parser().parse_args(common+['--output',str(b),'--epochs','2']))=='COMPLETED'
    assert json.loads((a/'history.json').read_text())==json.loads((b/'history.json').read_text())
    sa=torch.load(a/'latest.pt',weights_only=True); sb=torch.load(b/'latest.pt',weights_only=True)
    assert all(torch.equal(sa['model'][k],sb['model'][k]) for k in sa['model'])
    with np.load(a/'validation_embeddings.npz') as z:
        assert z['vectors'].shape==(8,8)
        assert not any(i in z['ids'] for i in ['8','9','10','11'])
    assert (a/'training_loss.png').is_file()
    assert (a/'validation-epoch-2/material_similarity.png').is_file()
    assert json.loads((a/'status.json').read_text())['test_evaluated'] is False
