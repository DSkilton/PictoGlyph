import csv
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from pictoglyphml.training.visual_research.data import sha256
from pictoglyphml.training.specialist_learning.api import create_app
from pictoglyphml.training.specialist_learning.evidence import append_review, connect, record_run, reviews_for_release
from pictoglyphml.models.specialist import ModelConfig, SpecialistModel, contrastive, occlude
from pictoglyphml.training.specialist_learning.train import apply_feedback, parser, run


@pytest.mark.parametrize('architecture', ['cnn','vit','hybrid'])
def test_model(architecture):
    torch.set_num_threads(2)
    model = SpecialistModel(ModelConfig(2, architecture, 32, 32, 1, 4, 8, 2))
    logits, identity, structure = model(torch.rand(4,3,32,32))
    assert logits.shape == (4,2)
    assert identity.shape == structure.shape == (4,8)
    assert torch.allclose(identity.norm(dim=1), torch.ones(4), atol=1e-5)
    loss = contrastive(identity, torch.tensor([0,0,1,1])) + logits.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert contrastive(identity, torch.arange(4)).item() == 0
    assert torch.isfinite(contrastive(identity[:1], torch.tensor([0])))


def test_occlusion():
    x = torch.zeros(2,3,32,32)
    y = occlude(x,.25,torch.Generator().manual_seed(3))
    assert y.mean().item() == .25
    assert x.sum() == 0


def test_feedback(tmp_path):
    graph = tmp_path/'graph.db'
    record_run(graph,'r',{}, {}, [('x','A','B',.7,'x.png','release','digest')])
    review_id = append_review(graph,1,'reviewer','correct_label','B','Evidence')
    reviews = reviews_for_release(graph,'release')
    row = {'id':'x','label':'A','sha256':'digest','partition':'train'}
    result, weights, used = apply_feedback([row],reviews,{'A':0,'B':1},3)
    assert result[0]['label'] == 'B' and row['label'] == 'A' and weights == [3] and used == [review_id]
    with pytest.raises(ValueError):
        apply_feedback([dict(row,partition='validation')],reviews,{'A':0,'B':1},3)
    with pytest.raises(ValueError):
        append_review(graph,1,'reviewer','correct_label',None,'Evidence')
    with connect(graph) as db:
        assert db.execute('SELECT count(*) FROM graph_edges').fetchone()[0] == 3
    app = create_app(graph,tmp_path,'test-secret-token-1234567890')
    client = TestClient(app)
    assert client.get('/queue').status_code == 401
    headers = {'X-Review-Token':'test-secret-token-1234567890'}
    assert client.get('/queue',headers=headers).json() == []
    assert len(client.get('/graph',headers=headers).json()) == 3


def test_training_smoke(tmp_path):
    rows = []
    for i, partition in enumerate(['train']*4+['validation']*2+['test']*2):
        image = Image.new('RGB',(32,32),'white')
        draw = ImageDraw.Draw(image)
        if i%2: draw.line((2+i,3,2+i,24), fill='black',width=3)
        else: draw.line((3,2+i,24,2+i), fill='black',width=3)
        path = tmp_path/f'{i}.png'; image.save(path)
        rows.append(dict(id=str(i),image_path=path.name,sha256=sha256(path),label=str(i%2),group=str(i),partition=partition,material='stone',representation='crop',training_approved='true'))
    manifest = tmp_path/'release.csv'
    with manifest.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    args = parser().parse_args(['--manifest',str(manifest),'--image-root',str(tmp_path),'--release-sha256',sha256(manifest),'--output',str(tmp_path/'out'),'--graph',str(tmp_path/'graph.db'),'--size','32','--width','32','--heads','4','--depth','1','--embedding','8','--epochs','1','--batch-size','4','--consistency-weight','.1','--publish'])
    assert 0 <= run(args) <= 1
    assert (args.output/'best.pt').exists()
    with connect(args.graph) as db:
        assert db.execute('SELECT count(*) FROM run').fetchone()[0] == 1
        assert all(int(row[0]) < 4 for row in db.execute('SELECT sample_id FROM prediction'))
        assert db.execute('SELECT count(*) FROM similarity').fetchone()[0] == 12
    args.parent = args.output/'best.pt'; args.output=tmp_path/'next'; args.use_feedback=True
    assert 0 <= run(args) <= 1
