from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pictoglyphml.training.visual_research.audit import audit, write_report
from pictoglyphml.training.visual_research.data import GlyphDataset, load_release, sha256
from pictoglyphml.models.visual import GlyphCNN
from pictoglyphml.configuration import learning as C


def atomic_save(value, path):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    os.replace(temp, path)


def atomic_json(value, path):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, path)


def encode(model, loader, device):
    model.eval()
    vectors, logits, targets = [], [], []
    with torch.inference_mode():
        for x, y in loader:
            scores, embedding = model(x.to(device))
            vectors.append(embedding.cpu())
            logits.append(scores.cpu())
            targets.append(y)
    return torch.cat(vectors), torch.cat(logits), torch.cat(targets)


def _run(args):
    rows = load_release(args.manifest, args.image_root, args.release_sha256)
    train_rows = [r for r in rows if r['partition']=='train']
    val_rows = [r for r in rows if r['partition']=='validation']
    classes = {name:i for i,name in enumerate(sorted({r['label'] for r in train_rows}))}
    if len(classes)<2 or not any(r['label'] in classes for r in val_rows):
        raise ValueError('Need at least two training classes and supported validation labels')
    if args.epochs<1 or args.batch_size<2 or args.patience<1 or args.size<32 or args.embedding_dim<2 or args.learning_rate<=0 or args.cpu_threads<1:
        raise ValueError('Invalid training configuration')
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    config = {k:v for k,v in vars(args).items() if k not in {'resume','epochs','output','manifest','image_root'}}
    config.update(classes=classes, torch_version=str(torch.__version__), code_sha256={str(p.relative_to(Path(__file__).resolve().parents[2])):sha256(p) for p in [*Path(__file__).parent.glob('*.py'), Path(__file__).resolve().parents[2]/'models/visual.py', Path(C.__file__)]})
    args.output.mkdir(parents=True, exist_ok=True)
    latest, best = args.output/'latest.pt', args.output/'best.pt'
    config_path = args.output/'configuration.json'
    if args.resume:
        if not latest.is_file() or json.loads(config_path.read_text())!=config:
            raise ValueError('Missing checkpoint or incompatible configuration')
    elif any(args.output.iterdir()):
        raise ValueError('Output directory is not empty; use --resume or a new directory')
    else:
        atomic_json(config, config_path)
    dataset = GlyphDataset(train_rows, args.image_root, classes, args.size, args.variant)
    ref_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(GlyphDataset(val_rows, args.image_root, classes, args.size, args.variant), batch_size=args.batch_size, shuffle=False)
    model = GlyphCNN(len(classes), args.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=C.DEFAULT_LR_PATIENCE, factor=C.DEFAULT_LR_FACTOR)
    criterion = nn.CrossEntropyLoss()
    start, best_loss, bad_epochs, history = 0, float('inf'), 0, []
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best_loss, bad_epochs, history = state['epoch'], state['best_loss'], state['bad_epochs'], state['history']
        torch.set_rng_state(state['rng'])
        if device.type=='cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if bad_epochs>=args.patience:
            raise ValueError('Training already early-stopped; start a new experiment to change stopping policy')
        if start>=args.epochs:
            raise ValueError('Requested epochs already completed; increase --epochs')
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    old_int = signal.signal(signal.SIGINT, request_stop)
    old_term = signal.signal(signal.SIGTERM, request_stop)
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.output/'tensorboard'), purge_step=start+1 if args.resume else None)
    status = 'COMPLETED'
    try:
        for epoch in range(start, args.epochs):
            if bad_epochs>=args.patience:
                status = 'EARLY_STOPPED'
                break
            if stop:
                status = 'INTERRUPTED'
                break
            generator = torch.Generator().manual_seed(args.seed+epoch)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
            model.train()
            total = 0.0
            for x, y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model(x.to(device))
                loss = criterion(logits, y.to(device))
                loss.backward()
                optimizer.step()
                total += float(loss.detach())*len(y)
            _, logits, targets = encode(model, val_loader, device)
            mask = targets>=0
            val_loss = float(criterion(logits[mask], targets[mask]))
            accuracy = float((logits[mask].argmax(1)==targets[mask]).float().mean())
            if not np.isfinite(val_loss):
                raise RuntimeError('Non-finite validation loss')
            improved = val_loss < best_loss
            if improved:
                best_loss, bad_epochs = val_loss, 0
            else:
                bad_epochs += 1
            scheduler.step(val_loss)
            record = {'epoch':epoch+1, 'train_loss':total/len(dataset), 'val_loss':val_loss, 'val_accuracy_supported':accuracy, 'val_supported':int(mask.sum()), 'val_total':len(targets), 'lr':optimizer.param_groups[0]['lr']}
            history.append(record)
            state = {'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(), 'epoch':epoch+1, 'best_loss':best_loss, 'bad_epochs':bad_epochs, 'history':history, 'rng':torch.get_rng_state(), 'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []}
            if improved:
                atomic_save(state, best)
            atomic_save(state, latest)
            atomic_json(history, args.output/'history.json')
            if writer:
                for key,value in record.items():
                    if key!='epoch': writer.add_scalar(key,value,epoch+1)
                writer.flush()
            print(json.dumps(record), flush=True)
            if stop:
                status = 'INTERRUPTED'
                break
            if bad_epochs>=args.patience:
                status = 'EARLY_STOPPED'
                break
        if status!='INTERRUPTED' and best.is_file():
            state = torch.load(best, map_location='cpu', weights_only=True)
            model.load_state_dict(state['model'])
            ref, _, _ = encode(model, ref_loader, device)
            val, _, _ = encode(model, val_loader, device)
            selected = train_rows+val_rows
            vectors = torch.cat([ref,val]).numpy()
            np.savez_compressed(args.output/'validation_embeddings.npz', ids=np.array([r['id'] for r in selected]), vectors=vectors)
            report_dir = args.output/f'validation-epoch-{len(history)}'
            report, pairs, rankings = audit(selected, vectors, seed=args.seed)
            report.update(manifest_sha256=args.release_sha256, checkpoint_sha256=sha256(best), vectors_sha256=sha256(args.output/'validation_embeddings.npz'))
            write_report(report_dir, report, pairs, rankings)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            ax.plot([r['epoch'] for r in history],[r['train_loss'] for r in history],label='Train')
            ax.plot([r['epoch'] for r in history],[r['val_loss'] for r in history],label='Validation')
            ax.set(xlabel='Epoch',ylabel='Cross-entropy loss'); ax.legend(); fig.tight_layout()
            fig.savefig(args.output/'training_loss.png',dpi=160); plt.close(fig)
        atomic_json({'status':status, 'epochs_completed':len(history), 'best_validation_loss':best_loss if history else None, 'test_evaluated':False},args.output/'status.json')
        return status
    except BaseException as exc:
        atomic_json({'status':'FAILED','error':str(exc),'test_evaluated':False},args.output/'status.json')
        raise
    finally:
        if writer: writer.close()
        signal.signal(signal.SIGINT,old_int)
        signal.signal(signal.SIGTERM,old_term)


def run(args):
    import fcntl
    if args.resume and args.output is None:
        raise ValueError('Resume requires explicit --output')
    args.output = args.output or C.new_output(prefix='visual-cnn')
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output.parent / (args.output.name + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args)


def parser():
    p = argparse.ArgumentParser(description='Specialist visual CNN; development partitions only')
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--image-root',type=Path,required=True)
    p.add_argument('--release-sha256',required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--size',type=int,default=96)
    p.add_argument('--embedding-dim',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--variant',choices=['rgb','gray'],default='rgb')
    p.add_argument('--tensorboard',action='store_true')
    p.add_argument('--resume',action='store_true')
    return p


if __name__=='__main__':
    result = run(parser().parse_args())
    raise SystemExit(75 if result=='INTERRUPTED' else 0)
