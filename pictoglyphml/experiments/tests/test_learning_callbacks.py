import json

import pytest
import torch

from pictoglyphml.configuration import learning as C
from pictoglyphml.training.specialist_learning.callbacks import TrainingCallbacks
from pictoglyphml.training.specialist_learning.train import parser, run
from pictoglyphml.training.visual_research.data import sha256
from test_visual_research import make_release


def test_output_defaults(monkeypatch,tmp_path):
    monkeypatch.setenv(C.OUTPUT_ROOT_ENV,str(tmp_path))
    a,b=C.new_output(),C.new_output()
    assert a!=b and a.parent==b.parent==tmp_path/'runs'


def test_interruption_and_resume(monkeypatch,tmp_path):
    root=tmp_path/'data'
    manifest,_=make_release(root)
    common=['--manifest',str(manifest),'--image-root',str(root),'--release-sha256',sha256(manifest),'--graph',str(tmp_path/'graph.db'),'--size','32','--width','32','--heads','4','--depth','1','--embedding','8','--epochs','2','--batch-size','4']
    interrupted,reference=tmp_path/'interrupted',tmp_path/'reference'
    args=parser().parse_args(common+['--output',str(interrupted)])
    original=TrainingCallbacks.epoch
    def interrupt(self,history,*rest):
        if history[-1]['epoch']==2:
            raise KeyboardInterrupt()
        return original(self,history,*rest)
    with monkeypatch.context() as patch:
        patch.setattr(TrainingCallbacks,'epoch',interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(args)
    assert json.loads((interrupted/'status.json').read_text())['status']=='INTERRUPTED'
    assert torch.load(interrupted/'latest.pt',weights_only=True)['epoch']==1
    args.resume=True
    run(args)
    run(parser().parse_args(common+['--output',str(reference)]))
    a=torch.load(interrupted/'latest.pt',weights_only=True)
    b=torch.load(reference/'latest.pt',weights_only=True)
    assert a['epoch']==b['epoch']==2
    assert all(torch.equal(a['model'][key],b['model'][key]) for key in a['model'])
    assert a['scheduler']==b['scheduler']
    assert (interrupted/'metrics.csv').is_file()
    assert (interrupted/'diagnostics/epoch-00001/cohorts.json').is_file()
    assert (interrupted/'diagnostics/epoch-00001/embeddings.npz').is_file()
    assert (interrupted/'diagnostics/epoch-00002/confusion.csv').is_file()
    assert (interrupted/'training.log').is_file()
