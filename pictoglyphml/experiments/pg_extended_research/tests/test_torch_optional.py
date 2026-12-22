import importlib.util
import unittest

@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed in packaging environment')
class TorchSmoke(unittest.TestCase):
    def test_all_optimisers_and_auxiliary_losses(self):
        import torch
        from pictoglyphml.experiments.pg_extended_research.baseline import GlyphCNN
        from pictoglyphml.experiments.pg_extended_research.vision import optimiser, OPTIMISERS, Decoder, Generator, Discriminator, contrastive_loss, mask_patches
        torch.set_num_threads(1)
        x=torch.rand(4,3,32,32); y=torch.tensor([0,1,0,1])
        for name in OPTIMISERS:
            model=GlyphCNN(2,16);opt=optimiser(model,name,.001,.01)
            loss=torch.nn.functional.cross_entropy(model(x)[0],y)
            loss.backward();opt.step();self.assertTrue(torch.isfinite(loss))
        model=GlyphCNN(2,16)
        masked,mask=mask_patches(x,.5)
        pred=Decoder(16,32)(model.encoder(masked))
        self.assertEqual(pred.shape,x.shape)
        self.assertGreater(mask.sum().item(),0)
        loss=contrastive_loss(model.encoder(x),model.encoder(masked));loss.backward()
        self.assertTrue(torch.isfinite(loss))
        gen=Generator(2,32);dis=Discriminator(2)
        fake=gen(torch.rand(4,64),y);self.assertEqual(fake.shape,x.shape)
        dis(fake,y).mean().backward()

    def test_headless_training_with_missing_test_image(self):
        import csv
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from pictoglyphml.experiments.pg_extended_research.__main__ import main
        from pictoglyphml.experiments.pg_extended_research.common import sha
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rel=root/'release';rel.mkdir();images=root/'images';images.mkdir()
            rows=[]
            for i in range(12):
                p=images/f'{i}.png'
                data=np.random.default_rng(i).integers(0,255,(32,32,3),dtype=np.uint8)
                Image.fromarray(data).save(p)
                rows.append(dict(id=str(i),image_path=p.name,sha256=sha(p),label=str(i%2),partition='train' if i<8 else ('validation' if i<11 else 'test'),group=f'g{i}',training_approved='true'))
            (images/'11.png').unlink()
            f=rel/'manifest.csv'
            with f.open('w',newline='') as h:
                w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            for arm,opts in [('base',[]),('ssl',['--pretrain','masked']),('gan',['--allow-synthetic','--synthetic-fraction','.25']),('prune',['--prune-fraction','.3'])]:
                out=root/arm
                main(['vision','--manifest',str(f),'--release-sha256',sha(f),'--image-root',str(images),'--output',str(out),'--device','cpu','--epochs','1','--pretrain-epochs','1','--gan-epochs','1','--workers','0','--cpu-threads','1','--size','32','--embedding-dim','16','--batch-size','4','--export-embeddings',*opts])
                self.assertFalse(json.loads((out/'summary.json').read_text())['reserved_test_evaluated'])
                self.assertEqual(np.load(out/'embeddings/vectors.npy').shape,(11,16))
            main(['report','--runs',str(root),'--output',str(root/'reports')])
            self.assertTrue((root/'reports/pruning_runs.csv').exists())
