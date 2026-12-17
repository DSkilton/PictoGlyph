import argparse
import hashlib
import json
import random
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from pictoglyphml.training.visual_research.data import GlyphDataset, load_release, sha256
from pictoglyphml.training.specialist_learning.evidence import record_run, reviews_for_release
from pictoglyphml.models.specialist import ModelConfig, SpecialistModel, contrastive, occlude
from pictoglyphml.training.specialist_learning.callbacks import TrainingCallbacks, atomic_json, atomic_checkpoint, rng_state, restore_rng
from pictoglyphml.configuration import learning as C


def apply_feedback(rows, reviews, classes, multiplier):
    latest = {r['sample_id']: r for r in reviews}
    selected, weights, used = [], [], []
    for original in rows:
        if original['partition'] != C.TRAIN_PARTITION:
            raise ValueError('Feedback restricted to training partition')
        row = dict(original)
        review = latest.get(row['id'])
        weight = 1.
        if review:
            if review['crop_hash'] != row['sha256'].lower():
                raise ValueError('Reviewed crop checksum mismatch')
            used.append(review['id'])
            if review['decision'] in {'ambiguous', 'segmentation_issue'}:
                continue
            if review['decision'] == 'correct_label':
                if review['corrected_label'] not in classes:
                    raise ValueError('New class requires a separate release and training run')
                row['label'] = review['corrected_label']
            weight = multiplier
        selected.append(row)
        weights.append(weight)
    return selected, weights, used


@torch.inference_mode()
def evaluate(model, rows, root, classes, args, fraction=0.):
    loader = DataLoader(GlyphDataset(rows, root, classes, args.size, args.variant), batch_size=args.batch_size)
    model.eval()
    scores, vectors, labels = [], [], []
    generator = torch.Generator().manual_seed(args.seed + C.EVALUATION_SEED_OFFSET)
    for x, y in loader:
        logits, identity, _ = model(occlude(x, fraction, generator).to(args.device))
        scores.append(logits.cpu()); vectors.append(identity.cpu()); labels.append(y)
    return torch.cat(scores), torch.cat(vectors), torch.cat(labels)


def metrics(scores, labels, reference, reference_labels, vectors):
    mask = labels >= 0
    original_total = len(labels)
    confidence = scores.softmax(1).max(1).values
    open_set = {'known':int(mask.sum()), 'unknown':int((~mask).sum()), 'unknown_detection_auroc':None}
    if mask.any() and (~mask).any():
        from sklearn.metrics import roc_auc_score
        open_set['unknown_detection_auroc'] = float(roc_auc_score((~mask).numpy(), (1-confidence).numpy()))
    if not mask.any():
        raise ValueError('No supported validation labels')
    y, scores, vectors = labels[mask], scores[mask], vectors[mask]
    predicted = scores.argmax(1)
    macro = torch.stack([(predicted[y == c] == c).float().mean() for c in y.unique()]).mean()
    reciprocal, top5 = [], []
    for x, target in zip(vectors.split(C.RETRIEVAL_BATCH_SIZE), y.split(C.RETRIEVAL_BATCH_SIZE)):
        similarity = x @ reference.T
        order = similarity.argsort(1, descending=True)
        matches = reference_labels[order].eq(target[:, None])
        ranks = torch.arange(1, len(reference)+1).expand_as(matches)
        best = ranks.masked_fill(~matches, len(reference)+1).min(1).values
        reciprocal.extend(torch.where(best <= len(reference), 1 / best.float(), 0.).tolist())
        top5.extend((best <= C.RETRIEVAL_TOP_K).float().tolist())
    return {'accuracy': float((predicted == y).float().mean()), 'macro_accuracy': float(macro), 'mrr': float(np.mean(reciprocal)), 'retrieval_top5': float(np.mean(top5)), 'supported': int(mask.sum()), 'total': original_total, 'open_set':open_set}


def _run(args, trial=None):
    if args.epochs < 1 or args.batch_size < 2 or args.cpu_threads < 1 or args.feedback_multiplier < 1 or args.learning_rate <= 0 or min(args.contrastive_weight, args.consistency_weight) < 0 or not 0 <= args.occlusion <= 1:
        raise ValueError('Invalid training parameters')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rows = load_release(args.manifest, args.image_root, args.release_sha256)
    train_rows = [r for r in rows if r['partition'] == C.TRAIN_PARTITION]
    val_rows = [r for r in rows if r['partition'] == C.VALIDATION_PARTITION]
    classes = {name: i for i, name in enumerate(sorted({r['label'] for r in train_rows}))}
    if len(classes) < 2:
        raise ValueError('At least two training classes required')
    review_rows = reviews_for_release(args.graph, args.release_sha256.lower()) if args.use_feedback else []
    train_rows, weights, used = apply_feedback(train_rows, review_rows, classes, args.feedback_multiplier)
    if set(r['label'] for r in train_rows) != set(classes):
        raise ValueError('Feedback removed all examples of a class; create a new release')
    cfg = ModelConfig(len(classes), args.architecture, args.size, args.width, args.depth, args.heads, args.embedding, args.expansion, args.dropout)
    model = SpecialistModel(cfg).to(args.device)
    parent = None
    if args.parent:
        parent = sha256(args.parent)
        state = torch.load(args.parent, map_location='cpu', weights_only=True)
        if state['config'] != asdict(cfg) or state['classes'] != classes or state['release_sha256'] != args.release_sha256.lower():
            raise ValueError('Parent configuration, classes or release incompatible')
        model.load_state_dict(state['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    output = Path(args.output)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=args.lr_patience, factor=args.lr_factor)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {'resume','epochs'}}
    code_paths = list(Path(__file__).parent.glob('*.py')) + list((Path(__file__).parent.parent/'visual_research').glob('*.py')) + [Path(C.__file__), Path(__file__).resolve().parents[2]/'models/visual.py', Path(__file__).resolve().parents[2]/'models/specialist.py']
    configuration.update(model=asdict(cfg), classes=classes, parent_checkpoint_sha256=parent, review_ids=used, torch_version=str(torch.__version__), code_sha256={str(p.relative_to(Path(__file__).resolve().parents[2])):sha256(p) for p in code_paths})
    dataset = GlyphDataset(train_rows, args.image_root, classes, args.size, args.variant)
    history, best, best_epoch, bad_epochs, start = [], -1., None, 0, 0
    if args.resume:
        previous = json.loads((output/'configuration.json').read_text())
        run_id = previous.pop('run_id')
        if previous != configuration:
            raise ValueError('Resume configuration, source code or reviews changed')
        if (output/'status.json').exists() and json.loads((output/'status.json').read_text())['status'] in {'COMPLETED','EARLY_STOPPED','PRUNED'}:
            raise ValueError('Finalised run cannot be resumed; use a new run or parent checkpoint')
        state = torch.load(output/'latest.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history, best, best_epoch, bad_epochs, start = state['history'], state['best'], state['best_epoch'], state['bad_epochs'], state['epoch']
        restore_rng(state['rng'])
        if start > args.epochs:
            raise ValueError('Requested epochs precede latest checkpoint')
    else:
        output.mkdir(parents=True, exist_ok=False)
        run_id = uuid.uuid4().hex
        atomic_json(output/'configuration.json', dict(configuration, run_id=run_id))
    configuration['run_id'] = run_id
    callbacks = None
    status = 'COMPLETED'
    try:
        callbacks = TrainingCallbacks(output, args, model, start)
        atomic_json(output/'status.json', {'status':'RUNNING','test_evaluated':False})
        callbacks.logger.info('Release=%s train=%s validation=%s configuration=%s', args.release_sha256, len(train_rows), len(val_rows), json.dumps(configuration))
        for epoch in range(start, args.epochs):
            if bad_epochs >= args.patience:
                status = 'EARLY_STOPPED'
                break
            generator = torch.Generator().manual_seed(args.seed + epoch)
            sampler = WeightedRandomSampler(weights, len(dataset), replacement=True, generator=generator) if args.use_feedback else None
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler, generator=generator)
            model.train(); total = 0.
            for x, y in loader:
                x, y = x.to(args.device), y.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                logits, identity, structure = model(x)
                loss = F.cross_entropy(logits, y)
                if args.contrastive_weight:
                    loss = loss + args.contrastive_weight * contrastive(identity, y)
                if args.consistency_weight and len(y) > 1:
                    altered = occlude(x, args.occlusion, generator)
                    _, _, alternate = model(altered)
                    instances = torch.arange(len(y), device=y.device).repeat(2)
                    loss = loss + args.consistency_weight * contrastive(torch.cat([structure, alternate]), instances)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), C.DEFAULT_MAX_GRAD_NORM); optimizer.step()
                total += float(loss.detach()) * len(y)
            ref_scores, ref_vectors, ref_labels = evaluate(model, train_rows, args.image_root, classes, args)
            val_scores, val_vectors, val_labels = evaluate(model, val_rows, args.image_root, classes, args)
            report = metrics(val_scores, val_labels, ref_vectors, ref_labels, val_vectors)
            objective = (report['macro_accuracy'] + report['mrr']) / 2
            scheduler.step(objective)
            entry = dict(epoch=epoch+1, train_loss=total/len(dataset), objective=objective, lr=optimizer.param_groups[0]['lr'], resources=callbacks.resources(), **report)
            history.append(entry)
            improved = objective > best
            if improved:
                best, best_epoch, bad_epochs = objective, epoch+1, 0
            else:
                bad_epochs += 1
            callbacks.epoch(history, val_rows, val_scores, val_labels, val_vectors)
            state = {'model':model.state_dict(), 'config':asdict(cfg), 'classes':classes, 'release_sha256':args.release_sha256.lower(), 'optimizer':optimizer.state_dict(), 'scheduler':scheduler.state_dict(), 'rng':rng_state(args.device), 'epoch':epoch+1, 'history':history, 'best':best, 'best_epoch':best_epoch, 'bad_epochs':bad_epochs}
            if improved:
                atomic_checkpoint(output/'best.pt', state)
            atomic_checkpoint(output/'latest.pt', state)
            print(json.dumps(entry), flush=True)
            if trial is not None:
                trial.report(objective, epoch)
                if trial.should_prune():
                    import optuna
                    raise optuna.TrialPruned()
        if bad_epochs >= args.patience:
            status = 'EARLY_STOPPED'
        model.load_state_dict(torch.load(output/'best.pt', map_location='cpu', weights_only=True)['model'])
        ref_scores, ref_vectors, ref_labels = evaluate(model, train_rows, args.image_root, classes, args)
        val_scores, val_vectors, val_labels = evaluate(model, val_rows, args.image_root, classes, args)
        np.savez_compressed(output/'development_embeddings.npz', ids=np.array([r['id'] for r in train_rows+val_rows]), partitions=np.array(['train']*len(train_rows)+['validation']*len(val_rows)), identity=torch.cat([ref_vectors,val_vectors]).numpy())
        occlusion_reports = {}
        for fraction in C.OCCLUSION_FRACTIONS:
            scores, vectors, labels = evaluate(model, val_rows, args.image_root, classes, args, fraction)
            occlusion_reports[str(fraction)] = metrics(scores, labels, ref_vectors, ref_labels, vectors)
        report = {'status':status, 'best_epoch':best_epoch, 'objective':best, 'occlusion':occlusion_reports, 'checkpoint_sha256':sha256(output/'best.pt'), 'test_evaluated':False, 'tensorboard_enabled':callbacks.writer is not None}
        errors, relationships = [], []
        if args.publish:
            inverse = {v:k for k,v in classes.items()}
            confidence, predictions = ref_scores.softmax(1).max(1)
            for i, row in enumerate(train_rows):
                if predictions[i] != ref_labels[i]:
                    errors.append((row['id'], row['label'], inverse[int(predictions[i])], float(confidence[i]), row['image_path'], args.release_sha256.lower(), row['sha256'].lower()))
            for start in range(0, len(train_rows), C.RETRIEVAL_BATCH_SIZE):
                scores = ref_vectors[start:start+C.RETRIEVAL_BATCH_SIZE] @ ref_vectors.T
                for local, score in enumerate(scores):
                    i = start + local; score[i] = -torch.inf
                    values, indices = score.topk(min(C.GRAPH_NEIGHBOURS, len(train_rows)-1))
                    for val, j in zip(values.tolist(), indices.tolist()):
                        relationships.append((args.release_sha256.lower()+':'+train_rows[i]['id'], args.release_sha256.lower()+':'+train_rows[j]['id'], val))
        record_run(args.graph, run_id, configuration, report, errors, relationships)
        atomic_json(output/'status.json', report)
        return best
    except BaseException as exc:
        if callbacks:
            callbacks.logger.exception("Run stopped")
        atomic_json(output/'status.json', {'status':'PRUNED' if type(exc).__name__ == 'TrialPruned' else 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED', 'error':str(exc), 'test_evaluated':False})
        raise
    finally:
        if callbacks:
            callbacks.close()


def run(args, trial=None):
    import fcntl
    from copy import copy
    args = copy(args)
    if args.resume and args.output is None:
        raise ValueError('Resume requires explicit --output')
    if args.resume and trial is not None:
        raise ValueError('Trial resume is not supported')
    if min(args.patience, args.snapshot_interval, args.histogram_interval) < 1 or args.lr_patience < 0 or not 0 < args.lr_factor < 1:
        raise ValueError('Invalid callback parameters')
    args.output = Path(args.output) if args.output is not None else C.new_output()
    args.graph = Path(args.graph) if args.graph is not None else C.output_root()/C.GRAPH_DIRECTORY/C.GRAPH_FILENAME
    if args.tensorboard_dir is None:
        args.tensorboard_dir = C.output_root()/C.TENSORBOARD_DIRECTORY/args.output.relative_to(C.output_root()) if args.tensorboard and args.output.is_relative_to(C.output_root()) else args.output/'tensorboard'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.output.parent / (args.output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(args, trial)


def parser():
    p = argparse.ArgumentParser()
    for name in ('manifest','image-root'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--release-sha256', required=True)
    p.add_argument('--output', type=Path); p.add_argument('--graph', type=Path)
    p.add_argument('--resume', action='store_true'); p.add_argument('--tensorboard', action='store_true'); p.add_argument('--tensorboard-dir', type=Path)
    p.add_argument('--patience', type=int, default=C.DEFAULT_EARLY_STOP_PATIENCE); p.add_argument('--lr-patience', type=int, default=C.DEFAULT_LR_PATIENCE); p.add_argument('--lr-factor', type=float, default=C.DEFAULT_LR_FACTOR)
    p.add_argument('--snapshot-interval', type=int, default=C.DEFAULT_SNAPSHOT_INTERVAL); p.add_argument('--histogram-interval', type=int, default=C.DEFAULT_HISTOGRAM_INTERVAL)
    p.add_argument('--architecture', choices=C.ARCHITECTURES, default='hybrid')
    p.add_argument('--device', default='cpu'); p.add_argument('--variant', choices=C.IMAGE_VARIANTS, default='rgb')
    for name, value in C.DEFAULT_SPECIALIST_INTS.items():
        p.add_argument('--'+name, type=int, default=value)
    for name, value in C.DEFAULT_SPECIALIST_FLOATS.items():
        p.add_argument('--'+name, type=float, default=value)
    p.add_argument('--parent', type=Path); p.add_argument('--use-feedback', action='store_true'); p.add_argument('--publish', action='store_true')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
