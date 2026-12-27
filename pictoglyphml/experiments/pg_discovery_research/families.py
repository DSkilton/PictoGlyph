"""P53 and P54. Fit visual families before using sign labels or inspecting held readings."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json

import numpy as np

from ..pg_context_learning import multimodal as image, study
from ..pg_extended_research.common import json_write
from ..pg_symbol_research import appearance, visual_review


@dataclass
class _Crops:
    keys: list
    groups: np.ndarray
    letters: list
    pixel_hash: str

    def digest(self, records):
        queries = list(zip(self.keys, self.letters, self.groups.tolist(), strict=True))
        contexts = [[r['group'], image._catalogue(r)] for r in records]
        identity = json.dumps([self.pixel_hash, queries, contexts, None], ensure_ascii=False)
        return self.pixel_hash, sha256(identity.encode()).hexdigest()


def _replay(data, arm):
    train, val = study.cohort(data, 'hiragana', arm)
    image._guard(train, val)
    folder = data['p46'] / f'P46-{arm}'
    meta = json.loads((folder / 'hiragana-clusters.json').read_text(encoding='utf8'))
    if meta.get('reserved_test_evaluated') is not False:
        raise ValueError('Need development-only P46 evidence')
    manifest = image.load_release(data['root']/'releases/hiragana-v1-approved/manifest.csv', image.RELEASE_SHA)

    def load(groups, side, partition):
        idx = {group['group']: i for i, group in enumerate(groups)}
        if list(idx) != meta[side + '_groups']:
            raise ValueError('Changed P46 group selection')
        if (partition == 'validation' or arm == 'full') and set(idx) != {r['group'] for r in manifest if r['partition'] == partition}:
            raise ValueError('Incomplete P46 release partition')
        rows = [r for r in manifest if r['partition'] == partition and r['group'] in idx]
        ids = [r['id'] for r in rows]
        positions = np.array([idx[r['group']] for r in rows])
        letters = [chr(int(r['label'].split('U+')[-1], 16)) for r in rows]
        if Counter(zip(positions, letters)) != Counter((i, t) for i, group in enumerate(groups) for t in group['tokens']):
            raise ValueError('Changed P46 group counts')
        return _Crops(ids, positions, letters, meta.get(side + '_pixels_sha256', ''))

    sample, held = load(train, 'train', 'train'), load(val, 'eval', 'validation')
    if len(held.keys) != meta['n'] or held.digest(val)[1] != meta['eval_sha256']:
        raise ValueError('Changed P46 queries')
    with np.load(folder/'hiragana-clusters.npz', allow_pickle=False) as cache:
        if (cache['train_ids'].tolist() != sample.keys or cache['ids'].tolist() != held.keys
                or not np.array_equal(cache['groups'], held.groups)):
            raise ValueError('Changed P46 crop identities')
        alphabet = sorted(set(sample.letters))
        index = {t: i for i, t in enumerate(alphabet)}
        if (alphabet != meta['classes'] or alphabet != cache['classes'].tolist()
                or not np.array_equal(cache['truth'], [index.get(t, -1) for t in held.letters])):
            raise ValueError('Changed P46 label identities')
        members, queries, centres = cache['train_cluster'], cache['cluster'], cache['centres']
    if centres.ndim != 2 or centres.shape[1] != 256 or len(centres) > 256 or not np.isfinite(centres).all():
        raise ValueError('Invalid P46 centres')
    for indices, panel in [(members, sample), (queries, held)]:
        if (indices.dtype.kind not in 'iu' or indices.shape != (len(panel.keys),) or indices.min() < 0
                or indices.max() >= len(centres)):
            raise ValueError('Invalid P46 membership')
    return train, val, sample, held, members, queries, centres


def _printed(data, arm, device):
    train, val, sample, held = appearance._greek(data, arm)
    train_pixels, held_pixels = (appearance._pooled(panel, device) for panel in (sample, held))
    members, queries, centres = appearance._memberships(train_pixels, held_pixels, 64)
    return train, val, sample, held, members, queries, centres.cpu().numpy()


def _hist(members, y, size):
    hist = np.zeros((size, int(y.max()) + 1), dtype=np.int64)
    np.add.at(hist, (members, y), 1)
    return hist


def _sequence(pairs, queries, y, prior):
    counts = defaultdict(lambda: np.zeros_like(prior))
    for (left, right), label in zip(pairs, y, strict=True):
        for key in [('L', left), ('R', right), ('pair', left, right)]:
            counts[key][label] += 1

    def vote(left, right):
        one = counts['L', left] + counts['R', right] + 5 * prior
        two = counts['pair', left, right] + 5 * one / one.sum()
        return np.log((two / two.sum()) / prior)

    return np.stack([vote(*query) for query in queries])


def _fusion(train, val, sample, held, members, queries, centres, device, stage):
    import torch

    image._guard(train, val)
    if not all(g.get('ordered') for g in train + val) or not sample.adjacent or not held.adjacent:
        raise ValueError('Visual context needs true sequence positions')
    alphabet, y = appearance._labels(sample)
    counts = _hist(members, y, len(centres))
    prior = np.bincount(y) / len(y)
    distribution = counts + 5 * prior
    likelihood = np.log((distribution / distribution.sum(1, keepdims=True)) / prior)
    rng = np.random.default_rng(5317)
    shuffled = list(sample.adjacent)
    for group in np.unique(sample.groups):
        idx = np.flatnonzero(sample.groups == group)
        for a, b in zip(idx, rng.permutation(idx)):
            shuffled[a] = sample.adjacent[b]
    order, random = (_sequence(pairs, held.adjacent, y, prior) for pairs in [sample.adjacent, shuffled])
    visual, vote, control, base = [torch.as_tensor(x, dtype=torch.float32, device=device)
                                    for x in (likelihood[queries], order, random, np.log(prior))]
    combined = base + visual + vote
    methods = dict(visual=base+visual, context=base+vote, combined=combined, shuffled_context=base+visual+control,
                   p46=torch.as_tensor(counts[queries], device=device))
    leaders = combined.argsort(dim=1, descending=True, stable=True)[:, :3]
    evidence = dict(cluster=queries, centres=centres, adjacent=held.adjacent)
    for name, values in [('prior', base.expand_as(vote)), ('shape', visual), ('sequence', vote), ('total', combined)]:
        evidence[name + '_vote'] = values.gather(1, leaders).cpu().numpy()
    return appearance._score(stage, 'sicily-greek-fusion', train, val, sample, held, alphabet, methods, evidence)


def _links(centres, device):
    import torch

    shapes = torch.nn.functional.normalize(torch.as_tensor(centres, dtype=torch.float32, device=device))
    similarity = shapes @ shapes.T
    similarity.fill_diagonal_(-torch.inf)
    links = similarity.argmax(1).cpu().numpy()
    order = np.random.default_rng(5417).permutation(len(links))
    shuffled = np.empty_like(links)
    shuffled[order] = order[links]
    return links, shuffled, similarity.cpu().numpy()


def _expected_credit(hist, queries, targets, k):
    """Average fractional top-k credit over every possible non-self family link."""
    k = min(k, hist.shape[1])
    boundary = np.partition(hist, -k, axis=1)[:, -k, None]
    above, tied = hist > boundary, hist == boundary
    credits = above + tied * ((k - above.sum(1)) / tied.sum(1))[:, None]
    other = (credits.sum(0)[targets] - credits[queries, targets]) / (len(hist) - 1)
    return np.where(targets >= 0, other, 0.)


def _cards(sample, members, hist, alphabet, y, links, shuffled, similarity):
    out = []
    positions = [np.flatnonzero(members == i) for i in range(len(hist))]
    groups = [Counter(int(g) for g in sample.groups[ix]) for ix in positions]
    joint = [Counter(zip(sample.groups[ix].tolist(), y[ix].tolist())) for ix in positions]

    def cross(counts, i, j):
        return sum(n * counts[j][key] for key, n in counts[i].items())

    def describe(i):
        rank = np.argsort(-hist[i], kind='stable')
        return dict(cluster=i, n=len(positions[i]), groups=len(groups[i]),
                    leading={alphabet[j]: int(hist[i, j]) for j in rank[:3] if hist[i, j] > 0},
                    examples=[sample.keys[p] for p in positions[i][:3]])

    for i, other in enumerate(links):
        j = int(other)
        pairs = len(positions[i]) * len(positions[j]) - cross(groups, i, j)
        same = int(hist[i] @ hist[j]) - cross(joint, i, j)
        out.append(dict(source=describe(i), target=describe(j), similarity=float(similarity[i, j]),
                        reciprocal=int(links[j]) == i, shuffled_target=int(shuffled[i]),
                        different_group_pairs=pairs, same_label_pairs=same,
                        across_group_agreement=same / pairs if pairs else None))
    return sorted(out, key=lambda card: -card['similarity'])


def _variants(train, val, sample, held, members, queries, centres, device, stage, dataset):
    import torch

    image._guard(train, val)
    if len(centres) < 3 or not np.array_equal(np.unique(members), np.arange(len(centres))):
        return [dict(dataset=dataset, metric='top1', method=name, n=len(queries), value=None, status='BLOCKED_DATA',
                     eval_sha256=held.digest(val)[1], train_n=len(members),
                     reason='Need at least three occupied visual families') for name in ('linked', 'shuffled_links')]
    links, shuffled, similarity = _links(centres, device)
    alphabet, y = appearance._labels(sample)
    hist = _hist(members, y, len(centres))
    cards = _cards(sample, members, hist, alphabet, y, links, shuffled, similarity)
    json_write(stage / f'{dataset}-links.json', cards)
    source = torch.as_tensor(hist, device=device)
    indices = dict(linked=links[queries], shuffled_links=shuffled[queries], own=queries)
    methods = {k: source[torch.as_tensor(v, device=device)] for k, v in indices.items()}
    methods['frequency'] = source.sum(0).expand_as(methods['own'])
    evidence = dict(cluster=queries, links=links, shuffled=shuffled, centres=centres)
    index = {t: i for i, t in enumerate(alphabet)}
    targets = np.array([index.get(t, -1) for t in held.letters])
    first = _expected_credit(hist, queries, targets, 1)
    evidence['uniform_other_credit'] = first
    rows = appearance._score(stage, dataset, train, val, sample, held, alphabet, methods, evidence)
    _, groups = np.unique(held.groups, return_inverse=True)
    equal = np.bincount(groups, weights=first) / np.bincount(groups)
    measures = dict(top1=first.mean(), top3=_expected_credit(hist, queries, targets, 3).mean(), equal_group_top1=equal.mean())
    rows.extend(dict(rows[0], metric=key, method='uniform_other', value=float(value)) for key, value in measures.items())
    return rows


def _page(stage, title, body):
    (stage / 'evidence.html').write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{title}</title><style>{visual_review.STYLE}</style></head><body><main><small>PICTOGLYPH · LOCAL REVIEW</small>'
        f'<h1>{title}</h1>{"".join(body)}</main></body></html>', encoding='utf8')


def _pair_page(stage, datasets):
    body = ['<p>Each average training pattern points to the closest different family. The percentage is the fraction of '
            'training crop pairs from different groups sharing a label. Damage or style may also split a sign. '
            'These candidates need expert review. The cards are ordered by visual similarity alone.</p>']
    for name, title in datasets:
        path = stage / f'{name}-links.json'
        if not path.exists():
            continue
        body.append(f'<h2>{title}</h2><div class="grid">')
        with np.load(stage / f'{name}.npz', allow_pickle=False) as evidence:
            centres = evidence['centres']
        for pair in json.loads(path.read_text(encoding='utf8')):
            relation = 'Mutual' if pair['reciprocal'] else 'One way'
            score = pair['across_group_agreement']
            match = 'No cross-group pairs' if score is None else f'Cross-group agreement {score:.1%}'
            body.append(f'<article><small>{relation} · cosine {pair["similarity"]:.3f}</small>')
            for key in ('source', 'target'):
                item = pair[key]
                labels = ' · '.join(f'{escape(k)} × {int(v)}' for k, v in item['leading'].items())
                tile = visual_review._pattern(centres[item['cluster']])
                body.append(f'<div style="display:flow-root"><img alt="Family pattern" src="data:image/png;base64,{tile}">'
                            f'<strong>Family {item["cluster"]}</strong><br>{item["n"]:,} crops · {item["groups"]} groups'
                            f'<br>{labels}</div><details><summary>Example IDs</summary>{"<br>".join(map(escape, item["examples"]))}</details>')
            body.append(f'<b>{match}</b></article>')
        body.append('</div>')
    _page(stage, 'P54 · Candidate shape variants', body)


def _fusion_page(stage):
    body = ['<p>Damaged modern Greek print. Columns show the combined top three choices. The largest total wins. '
            'Votes are log scores, with fractional credit for ties. The first three available examples of each outcome '
            'compare the combined reading with shape evidence alone.</p>']
    with np.load(stage / 'sicily-greek-fusion.npz', allow_pickle=False) as data:
        z = {k: data[k] for k in data.files}
    delta = z['combined_credit'] - z['visual_credit']
    for label, mask in [('Improved', delta > 0), ('Declined', delta < 0), ('Tied', delta == 0)]:
        body.append(f'<h2>{label} · {mask.sum():,}</h2><div class="grid">')
        for i in np.flatnonzero(mask)[:3]:
            left, right = map(escape, z['adjacent'][i])
            truth = escape(z['classes'][z['truth'][i]]) if z['truth'][i] >= 0 else 'unseen'
            before = escape(z['classes'][z['visual'][i, 0]])
            pattern = visual_review._pattern(z['centres'][z['cluster'][i]])
            cols = ''.join(f'<th>{escape(z["classes"][j])}</th>' for j in z['combined'][i])
            body.append(f'<article><img alt="Family pattern" src="data:image/png;base64,{pattern}"><small>{escape(z["ids"][i])}</small>'
                        f'<br><strong>{left} _ {right}</strong> · expected {truth}<br>Shape choice {before}'
                        f'<table><thead><tr><th>Ranked</th>{cols}</tr></thead><tbody>')
            for field in ['prior', 'shape', 'sequence', 'total']:
                cells = ''.join(f'<td>{score:+.3f}</td>' for score in z[field + '_vote'][i])
                body.append(f'<tr><th>{field.title()}</th>{cells}</tr>')
            body.append('</tbody></table></article>')
        body.append('</div>')
    _page(stage, 'P53 · Visual families and neighbours', body)


def p53(data, arm, device, stage):
    rows = _fusion(*_printed(data, arm, device), device, stage)
    _fusion_page(stage)
    return rows


def p54(data, arm, device, stage):
    panels = [('sicily-greek-variants', 'Greek · damaged modern print')]
    rows = _variants(*_printed(data, arm, device), device, stage, panels[0][0])
    if 'hiragana' in data:
        panels.append(('hiragana-variants', 'Hiragana · manuscript crops'))
        rows.extend(_variants(*_replay(data, arm), device, stage, panels[-1][0]))
    _pair_page(stage, panels)
    return rows
