import csv
import json
import logging
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from pictoglyphml.configuration.learning import COHORT_FIELDS


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_checkpoint(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def rng_state(device):
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return {'torch':torch.get_rng_state(), 'cuda':torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [], 'python':random.getstate(), 'numpy':(kind, keys.tolist(), pos, has_gauss, cached)}


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
    random.setstate(state['python'])
    kind, keys, pos, has_gauss, cached = state['numpy']
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))


def write_csv(path, rows, fields):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


class TrainingCallbacks:
    def __init__(self, output, args, model, start):
        self.output, self.args, self.model = Path(output), args, model
        self.writer = None
        self.started = time.perf_counter()
        self.logger = logging.getLogger(f'pictoglyph.specialist.{self.output.resolve()}')
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = True
        self.handler = logging.FileHandler(self.output/'training.log', encoding='utf-8')
        self.handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.logger.addHandler(self.handler)
        try:
            if args.tensorboard:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(args.tensorboard_dir), purge_step=start+1 if start else None)
                if not start:
                    mode = model.training
                    model.eval()
                    try:
                        self.writer.add_graph(model, torch.zeros(1,3,args.size,args.size,device=args.device), use_strict_trace=False)
                    except Exception:
                        self.logger.exception('TensorBoard graph tracing failed; scalar logging remains active')
                    finally:
                        model.train(mode)
        except BaseException:
            self.close()
            raise
        self.logger.info('Training started at completed epoch %s; device=%s', start, args.device)

    def resources(self):
        data = {'elapsed_seconds':time.perf_counter()-self.started}
        try:
            import psutil
            data['rss_bytes'] = psutil.Process().memory_info().rss
            data['system_memory_available_bytes'] = psutil.virtual_memory().available
            data['disk_free_bytes'] = psutil.disk_usage(self.output).free
        except ImportError:
            pass
        if self.args.device.startswith('cuda'):
            data.update(cuda_allocated_bytes=torch.cuda.memory_allocated(self.args.device), cuda_reserved_bytes=torch.cuda.memory_reserved(self.args.device), cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.args.device))
        return data

    def epoch(self, history, rows, scores, labels, vectors):
        entry = history[-1]
        epoch = entry['epoch']
        atomic_json(self.output/'history.json', history)
        flat = [{**{k:v for k,v in record.items() if not isinstance(v,dict)}, **record['open_set'], **record.get('resources',{})} for record in history]
        fields = sorted(set().union(*(r.keys() for r in flat)))
        write_csv(self.output/'metrics.csv', flat, ['epoch']+[k for k in fields if k!='epoch'])
        predictions = scores.argmax(1).tolist()
        confidence = scores.softmax(1).max(1).values.tolist()
        confusion = Counter()
        errors = []
        cohorts = defaultdict(lambda: [0,0,0])
        for row, expected, predicted, score in zip(rows, labels.tolist(), predictions, confidence):
            confusion[(expected,predicted)] += 1
            if expected >= 0 and predicted != expected:
                errors.append({'id':row['id'],'expected':expected,'predicted':predicted,'confidence':score})
            for field in COHORT_FIELDS:
                cohort = cohorts[(field, row.get(field) or 'unknown')]
                cohort[0] += 1
                cohort[1] += int(expected >= 0)
                cohort[2] += int(expected >= 0 and predicted == expected)
        target = self.output/'diagnostics'/f'epoch-{epoch:05d}'
        target.mkdir(parents=True, exist_ok=True)
        write_csv(target/'confusion.csv', [dict(expected=a,predicted=b,count=n) for (a,b),n in sorted(confusion.items())], ['expected','predicted','count'])
        write_csv(target/'misclassifications.csv', errors, ['id','expected','predicted','confidence'])
        atomic_json(target/'cohorts.json', [dict(field=f,value=v,total=n,supported=s,correct=c,accuracy=c/s if s else None) for (f,v),(n,s,c) in sorted(cohorts.items())])
        if epoch == 1 or epoch % self.args.snapshot_interval == 0:
            np.savez_compressed(target/'embeddings.npz', ids=np.array([r['id'] for r in rows]), labels=labels.numpy(), vectors=vectors.numpy())
        if self.writer:
            for key,value in flat[-1].items():
                if key != 'epoch' and isinstance(value,(int,float)):
                    self.writer.add_scalar(key,value,epoch)
            if epoch == 1 or epoch % self.args.histogram_interval == 0:
                for name, parameter in self.model.named_parameters():
                    self.writer.add_histogram('weights/'+name, parameter.detach().cpu(), epoch)
            self.writer.flush()
        self.logger.info('Epoch %s metrics=%s', epoch, json.dumps(entry, allow_nan=False))

    def close(self):
        try:
            if self.writer:
                self.writer.close()
        finally:
            self.logger.removeHandler(self.handler)
            self.handler.close()
