import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ('region', 'period', 'material', 'genre', 'language', 'script')
PARTITIONS = ('train', 'validation', 'test')
CHECKS = ('rights', 'reading_order', 'canonical_signs', 'group_disjoint', 'near_duplicates', 'reserved_holdouts', 'context_leakage')
PAD, UNK = 0, 1


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_release(path, approval):
    evidence = json.loads(approval.read_text())
    if evidence.get('training_approved') is not True or evidence.get('sha256') != digest(path) or not str(evidence.get('reviewer', '')).strip() or not all(evidence.get('checks', {}).get(k) is True for k in CHECKS):
        raise ValueError('A real reviewed, hash-matched sequence release is required')
    rows, ids, groups, sequences = [], set(), {}, {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        part, group, identifier, signs = (r[k] for k in ('partition', 'group', 'id', 'signs'))
        if part not in PARTITIONS or not all(isinstance(v, str) and v.strip() for v in (group, identifier)) or identifier in ids or not isinstance(signs, list) or len(signs) < 3 or not all(isinstance(s, str) and s.strip() for s in signs):
            raise ValueError(f'Invalid sequence {identifier}')
        if r.get('reading_order_verified') is not True or not str(r.get('source', '')).strip():
            raise ValueError(f'Unverified order/source: {identifier}')
        if groups.setdefault(group, part) != part or sequences.setdefault(tuple(signs), part) != part:
            raise ValueError(f'Cross-partition group or exact sequence overlap: {identifier}')
        if not isinstance(r.get('context', {}), dict):
            raise ValueError(f'Invalid context: {identifier}')
        for k in FIELDS:
            v = r.get('context', {}).get(k)
            if v is not None and not isinstance(v, str):
                raise ValueError(f'Expected categorical context: {identifier}/{k}')
        for k in ('date_start', 'date_end'):
            v = r.get('context', {}).get(k)
            if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 10000):
                raise ValueError(f'Invalid date: {identifier}/{k}')
        a, b = (r.get('context', {}).get(k) for k in ('date_start', 'date_end'))
        if a is not None and b is not None and a > b:
            raise ValueError(f'Reversed date interval: {identifier}')
        ids.add(identifier)
        rows.append(r)
    if digest(path) != evidence['sha256'] or not all(any(r['partition'] == p for r in rows) for p in PARTITIONS):
        raise ValueError('Changed release or empty partition')
    return rows


def vocabulary(train):
    return {s: i + 2 for i, s in enumerate(sorted({s for r in train for s in r['signs']}))}


def context_encoder(train):
    vocab = {k: {v: i + 2 for i, v in enumerate(sorted({r.get('context', {}).get(k) for r in train if r.get('context', {}).get(k)}))} for k in FIELDS}
    offsets, width = {}, 0
    for k in FIELDS:
        offsets[k] = width
        width += len(vocab[k]) + 2
    def encode(r):
        c = r.get('context', {})
        values = [0.] * (width + 4)
        for k in FIELDS:
            v = c.get(k)
            values[offsets[k] + (vocab[k].get(v, 1) if v else 0)] = 1.
        for i, k in enumerate(('date_start', 'date_end')):
            v = c.get(k)
            if v is not None:
                values[width + 2*i] = v / 4000.
                values[width + 2*i + 1] = 1.
        return values
    return encode, vocab


def examples(rows, vocab, encode, window, task, mode, seed):
    import numpy as np
    contexts = [encode(r) for r in rows]
    if mode == 'shuffled':
        random.Random(seed).shuffle(contexts)
    if mode == 'missing':
        contexts = [encode({}) for r in rows]
    xs, cs, ys = [], [], []
    for r, context in zip(rows, contexts):
        tokens = [vocab.get(s, UNK) for s in r['signs']]
        for i in range(1, len(tokens) - (task == 'restore')):
            left = tokens[max(0, i-window):i]
            x = [PAD] * (window-len(left)) + left
            if task == 'restore':
                right = tokens[i+1:i+1+window]
                x += right + [PAD] * (window-len(right))
            xs.append(x)
            cs.append(context)
            ys.append(tokens[i])
    return np.asarray(xs, dtype='int64'), np.asarray(cs, dtype='float32'), np.asarray(ys, dtype='int64')


class CountBaseline:
    def __init__(self, x, y, vocab_size, window, task):
        self.counts = defaultdict(Counter)
        self.size = vocab_size - 2
        self.window, self.task = window, task
        for tokens, target in zip(x, y):
            for key in self.keys(tokens):
                self.counts[key][int(target)] += 1

    def keys(self, x):
        left = tuple(int(t) for t in x[:self.window])
        right = tuple(int(t) for t in x[self.window:])
        if self.task == 'restore':
            return [('both', left[-2:], right[:2]), ('both', left[-1:], right[:1]), ('left', left[-1:]), ()]
        return [('left', left[-3:]), ('left', left[-2:]), ('left', left[-1:]), ()]

    def evaluate(self, x, y):
        import numpy as np
        ranks, losses = [], []
        supported = 0
        for tokens, target in zip(x, y):
            target = int(target)
            if target < 2:
                ranks.append(float('inf'))
                continue
            supported += 1
            c = next(self.counts[k] for k in self.keys(tokens) if k in self.counts)
            scores = np.array([c.get(i, 0) + 0.1 for i in range(2, self.size + 2)])
            value = scores[target-2]
            ranks.append(1 + int((scores > value).sum()) + int((scores[:target-2] == value).sum()))
            losses.append(-math.log(value / scores.sum()))
        return metrics(ranks, losses, supported)


def metrics(ranks, losses, supported):
    n = len(ranks)
    return {'targets': n, 'supported': supported, 'coverage': supported/n, 'top1_all': sum(r <= 1 for r in ranks)/n, 'top5_all': sum(r <= 5 for r in ranks)/n, 'mrr_all': sum(1/r for r in ranks)/n, 'nll_supported': sum(losses)/len(losses) if losses else None, 'perplexity_supported': math.exp(sum(losses)/len(losses)) if losses else None}


def train_neural(train, valid, size, args, mode, out):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; not silently falling back')
    device = torch.device(args.device)
    def loader(data, shuffle):
        return DataLoader(TensorDataset(*(torch.from_numpy(a) for a in data)), batch_size=args.batch, shuffle=shuffle, generator=torch.Generator().manual_seed(args.seed), pin_memory=device.type == 'cuda')
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(size, args.width)
            self.position = nn.Parameter(torch.zeros(1, train[0].shape[1], args.width))
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(args.width, args.heads, args.width*2, batch_first=True, dropout=.1), num_layers=2, enable_nested_tensor=False)
            self.context = nn.Linear(train[1].shape[1], args.width)
            self.head = nn.Linear(args.width*2, size-2)
        def forward(self, x, c):
            hidden = self.encoder(self.token(x) + self.position)
            return self.head(torch.cat((hidden.mean(1), self.context(c)), 1))
    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best, stale, history = float('inf'), 0, []
    def evaluate():
        model.eval()
        ranks, losses, supported = [], [], 0
        with torch.no_grad():
            for x,c,y in loader(valid, False):
                x,c,y = x.to(device),c.to(device),y.to(device)
                logits = model(x,c)
                mask = y >= 2
                safe = (y-2).clamp_min(0)
                value = logits.gather(1,safe[:,None])
                index = torch.arange(size-2,device=device)[None,:]
                rank = 1 + (logits > value).sum(1) + ((logits == value) & (index < safe[:,None])).sum(1)
                ranks.extend(torch.where(mask,rank.float(),torch.inf).cpu().tolist())
                losses.extend(nn.functional.cross_entropy(logits[mask],safe[mask],reduction='none').cpu().tolist())
                supported += int(mask.sum())
        return metrics(ranks,losses,supported)
    for epoch in range(1,args.epochs+1):
        model.train()
        total, count = 0., 0
        for x,c,y in loader(train, True):
            x,c,y = x.to(device),c.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x,c),y-2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            total += float(loss.detach())*len(y)
            count += len(y)
        result = evaluate()
        history.append({'epoch':epoch,'train_nll':total/count,**result})
        print(json.dumps({'mode':mode,**history[-1]}),flush=True)
        score = result['nll_supported']
        if score is None:
            raise ValueError('No supported validation targets')
        if score < best:
            best, stale = score, 0
            best_result = {'epoch':epoch,**result}
            torch.save(model.state_dict(),out / f'{mode}.pt')
        else:
            stale += 1
            if stale >= args.patience:
                break
        (out / f'{mode}-history.json').write_text(json.dumps(history,indent=2))
    (out / f'{mode}-history.json').write_text(json.dumps(history,indent=2))
    return best_result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--release',type=Path,required=True)
    p.add_argument('--approval',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--task',choices=['next','restore'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--lr',type=float,default=.001)
    args = p.parse_args()
    if min(args.window,args.epochs,args.patience,args.batch,args.width,args.heads,args.threads) < 1 or args.width % args.heads or args.lr <= 0:
        p.error('Invalid training parameters')
    rows = load_release(args.release,args.approval)
    train, valid = ([r for r in rows if r['partition']==part] for part in ('train','validation'))
    vocab = vocabulary(train)
    if len(vocab)<2:
        raise ValueError('At least two training signs required')
    encode, context_vocab = context_encoder(train)
    args.output.mkdir(parents=True,exist_ok=False)
    summary = {'protocol':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'release_sha256':digest(args.release),'approval_sha256':digest(args.approval),'code_sha256':digest(Path(__file__)),'test_evaluated':False,'groups':{p:len({r['group'] for r in rows if r['partition']==p}) for p in PARTITIONS},'vocabulary':vocab,'context_vocabulary':context_vocab,'results':{}}
    tr = examples(train,vocab,encode,args.window,args.task,'missing',args.seed)
    va = examples(valid,vocab,encode,args.window,args.task,'missing',args.seed)
    summary['results']['count_baseline'] = CountBaseline(tr[0],tr[2],len(vocab)+2,args.window,args.task).evaluate(va[0],va[2])
    def save():
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    save()
    if not args.baseline_only:
        for mode in ('missing','genuine','shuffled'):
            tr = examples(train,vocab,encode,args.window,args.task,mode,args.seed)
            va = examples(valid,vocab,encode,args.window,args.task,mode,args.seed+1)
            summary['results'][mode] = train_neural(tr,va,len(vocab)+2,args,mode,args.output)
            save()
    print(json.dumps(summary['results'],indent=2))


if __name__ == '__main__':
    main()
