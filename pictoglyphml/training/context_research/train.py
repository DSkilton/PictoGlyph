from __future__ import annotations

import argparse
import csv
import json
import signal
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from pictoglyphml.training.visual_research.data import load_release, sha256
from pictoglyphml.training.visual_research.train import atomic_save, atomic_json
from ..extended.data import DevelopmentDataset, class_weights, load_context
from .encoding import ChronologyEncoder, ENCODINGS, shuffle_documents

from ..extended.metrics import classification, ranks
from ..extended.train import ExperimentModel, training_loss, encode

MODES = ('metadata', 'fusion', 'shuffled', 'missing')


def run(args):
    if args.mode not in MODES or min(args.epochs, args.patience, args.cpu_threads) < 1 or args.batch_size < 2 or args.size < 32 or args.embedding_dim < 2 or args.learning_rate <= 0:
        raise ValueError('Invalid experiment configuration')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Refusing to overwrite existing experiment')
    args.output.mkdir(parents=True, exist_ok=True)
    writer = None
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    old_handlers = [signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)]
    try:
        print('Verifying frozen release...', flush=True)
        rows = load_release(args.manifest, args.image_root, args.release_sha256)
        train = [r for r in rows if r['partition'] == 'train']
        val = [r for r in rows if r['partition'] == 'validation']
        classes = {label: i for i, label in enumerate(sorted({r['label'] for r in train}))}
        sounds = {}
        device = torch.device(args.device)
        torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
        context = None
        train_context = val_context = None
        shuffle_map = {}
        if args.mode in {'metadata', 'fusion', 'shuffled', 'missing'}:
            if not args.context or sha256(args.context) != args.context_sha256:
                raise ValueError('Reviewed context file is missing or changed')
            context = ChronologyEncoder(train, val, load_context(args.context, rows), args.encoding)
            train_context, val_context = context.encode(train), context.encode(val)
            if args.mode == 'shuffled':
                train_context, train_map = shuffle_documents(train, train_context, args.seed)
                val_context, val_map = shuffle_documents(val, val_context, args.seed + 1)
                shuffle_map = {'train': train_map, 'validation': val_map}
            elif args.mode == 'missing':
                train_context.zero_(); val_context.zero_()
        train_data = DevelopmentDataset(train, args.image_root, classes, args.size, args.variant, sounds, train_context, args.mode != 'metadata')
        val_data = DevelopmentDataset(val, args.image_root, classes, args.size, args.variant, sounds, val_context, args.mode != 'metadata')
        val_loader = DataLoader(val_data, batch_size=args.batch_size)
        model = ExperimentModel(len(classes), args.mode, args.embedding_dim, len(sounds), context.dimension if context else 0).to(device)
        targets = torch.tensor([classes[r['label']] for r in train])
        weights = class_weights(targets, len(classes))
        weights = weights.to(device)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config.update(classes=classes, sounds=sounds, context_vocab=context.fields if context else {}, torch_version=str(torch.__version__), train_classes=len(classes), code_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})
        config.update(chronology_fit=context.fit, shuffle_map=shuffle_map)
        atomic_json(config, args.output/'configuration.json')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=.5)
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(args.output/'tensorboard'))
        history, best, bad, status = [], float('inf'), 0, 'COMPLETED'
        for epoch in range(1, args.epochs+1):
            generator = torch.Generator().manual_seed(args.seed+epoch-1)
            loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
            model.train()
            total, seen = 0., 0
            for images, y, s, m in loader:
                if stopped:
                    break
                images, y, s, m = images.to(device), y.to(device), s.to(device), m.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits, _, sound_logits = model(images, m)
                loss = training_loss(args.mode, logits, y, weights, sound_logits, s)
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss')
                loss.backward(); optimizer.step()
                seen += len(y); total += float(loss.detach()) * len(y)
            if stopped:
                status = 'INTERRUPTED'; break
            logits, _, val_targets, sound = encode(model, val_loader, device)
            report, _ = classification(logits, val_targets, len(classes))
            if sound:
                report['sound_accuracy'] = float((sound[0].argmax(1)[sound[1]>=0] == sound[1][sound[1]>=0]).float().mean()) if (sound[1]>=0).any() else None
            improved = report['val_loss'] < best
            best, bad = (report['val_loss'], 0) if improved else (best, bad+1)
            scheduler.step(report['val_loss'])
            record = dict(report, epoch=epoch, train_loss=total/seen, image_exposures=seen, lr=optimizer.param_groups[0]['lr'])
            history.append(record)
            state = {'model':model.state_dict(), 'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(), 'epoch':epoch, 'history':history}
            if improved:
                atomic_save(state, args.output/'best.pt')
            atomic_save(state, args.output/'latest.pt'); atomic_json(history, args.output/'history.json')
            scalar = {k:v for k,v in record.items() if isinstance(v, (int,float))}
            if writer:
                for k,v in scalar.items():
                    if k != 'epoch': writer.add_scalar(k,v,epoch)
                writer.flush()
            print(json.dumps(scalar), flush=True)
            if bad >= args.patience:
                status = 'EARLY_STOPPED'; break
        if status == 'INTERRUPTED':
            atomic_json({'status':status, 'epochs_completed':len(history), 'test_evaluated':False},args.output/'status.json'); return 75
        state = torch.load(args.output/'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        print('Exporting best-checkpoint development embeddings...', flush=True)
        train_logits, ref, ref_labels, _ = encode(model, DataLoader(train_data,batch_size=args.batch_size), device)
        logits, query, query_labels, sound = encode(model,val_loader,device)
        report, confusion = classification(logits, query_labels, len(classes))
        if sound:
            report['sound_accuracy'] = float((sound[0].argmax(1)[sound[1]>=0] == sound[1][sound[1]>=0]).float().mean()) if (sound[1]>=0).any() else None
        retrieval, rank, nearest = ranks(ref, query, ref_labels, query_labels, device)
        print('Retrieval complete', flush=True)
        np.savez_compressed(args.output/'development_embeddings.npz', ids=np.array([r['id'] for r in train+val]), vectors=torch.cat((ref, query)).numpy())
        np.save(args.output/'confusion.npy', confusion.numpy())
        with (args.output/'validation_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            csv_writer = csv.writer(stream); csv_writer.writerow(['id','label','predicted','rank','top_id'])
            inverse = {i:k for k,i in classes.items()}
            for r,p,k,n in zip(val,logits.argmax(1).tolist(),rank,nearest):
                csv_writer.writerow([r['id'],r['label'],inverse[p],k,train[n]['id']])
        probabilities = train_logits.softmax(1)
        confidence, predictions = probabilities.max(1)
        errors = torch.where(predictions != ref_labels)[0].tolist()
        chosen = sorted(errors, key=lambda i: (-float(confidence[i]), train[i]['id']))[:500]
        with (args.output/'training-review.csv').open('w',newline='',encoding='utf-8') as stream:
            csv_writer = csv.writer(stream); csv_writer.writerow(['id','sha256','image_path','label','predicted','confidence','decision','reviewer','evidence','corrected_label'])
            for i in chosen:
                r = train[i]; csv_writer.writerow([r['id'],r['sha256'],r['image_path'],r['label'],inverse[int(predictions[i])],float(confidence[i]),'','','',''])
        report.update(retrieval=retrieval, best_epoch=state['epoch'], manifest_sha256=args.release_sha256, checkpoint_sha256=sha256(args.output/'best.pt'), vectors_sha256=sha256(args.output/'development_embeddings.npz'), training_review_candidates=len(chosen), training_review_sha256=sha256(args.output/'training-review.csv'), predictions_sha256=sha256(args.output/'validation_predictions.csv'), test_evaluated=False)
        if stopped:
            atomic_json({'status':'INTERRUPTED','epochs_completed':len(history),'test_evaluated':False},args.output/'status.json'); return 75
        atomic_json(report,args.output/'metrics.json')
        atomic_json({'status':status,'epochs_completed':len(history),'best_epoch':state['epoch'],'best_validation_loss':best,'test_evaluated':False,'metrics':report},args.output/'status.json')
        return 0
    except BaseException as exc:
        atomic_json({'status':'FAILED','error':str(exc),'test_evaluated':False},args.output/'status.json')
        raise
    finally:
        if writer: writer.close()
        for s,h in zip((signal.SIGINT,signal.SIGTERM),old_handlers): signal.signal(s,h)


def parser():
    p = argparse.ArgumentParser()
    for name in ('manifest','image-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--release-sha256',required=True)
    p.add_argument('--mode',choices=MODES,required=True)
    p.add_argument('--encoding',choices=ENCODINGS,required=True)
    p.add_argument('--device',default='cpu'); p.add_argument('--variant',choices=['rgb','gray'],default='rgb')
    for name, default in [('epochs',20),('batch-size',32),('seed',17),('size',96),('embedding-dim',128),('patience',5),('cpu-threads',2)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--tensorboard',action='store_true')
    p.add_argument('--context',type=Path,required=True)
    p.add_argument('--context-sha256',required=True)
    return p


if __name__ == '__main__':
    raise SystemExit(run(parser().parse_args()))
