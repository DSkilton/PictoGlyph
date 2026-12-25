"""Does filling missing letters improve recovery of documented translation cues?"""
from collections import defaultdict

import numpy as np

from .design import blocked
from .reasoning import Evidence


def variants(model, row, identity):
    output = {k: [] for k in ('clean', 'damaged', 'sequence', 'sequence_metadata', 'integrated')}
    adjusted = .35*np.log(model.metadata(row) / model.prior)
    for source, seq in zip(row['sequence_ids'], row['sequences'], strict=True):
        if source != identity:
            continue
        for i, letter in enumerate(seq):
            if i % 3 != 1 or i+1 == len(seq):
                for result in output.values():
                    result.append(letter)
                continue
            local, graph = model.local(seq[i-1], seq[i+1])
            base = np.log(local)
            scores = dict(sequence=base, sequence_metadata=base+adjusted,
                          integrated=base+adjusted+.25*np.log(graph / model.prior))
            output['clean'].append(letter)
            output['damaged'].append('?')
            for name, score in scores.items():
                output[name].append(model.labels[score.argmax()])
    return {k: ''.join(v) for k, v in output.items()}


def run(train, val, fit, queries, seed, score):
    if not fit or not queries:
        return blocked('No English anchors for cue evaluation')
    lookup = {r['group']:r for r in val}
    model = Evidence(train, seed)
    readings = defaultdict(list)
    missing = 0
    for group, identity, text, _ in queries:
        options = variants(model, lookup[group], identity)
        if options['clean'] != text:
            raise ValueError('Translation and sequence evidence are misaligned')
        missing += options['damaged'].count('?')
        for method, candidate in options.items():
            readings[method].append(candidate)
    model.local.cache_clear()
    if not missing:
        return blocked('No eligible interior letters in aligned readings')
    values = {}
    for method, texts in readings.items():
        records = [(g, i, text, label) for (g,i,_,label),text in zip(queries, texts, strict=True)]
        result = score(fit, records, seed)
        if result['status'] != 'COMPLETE':
            return blocked(result['note'])
        values[method] = result['value']
    return dict(status='COMPLETE', metric='cue_macro_auc', n=len(queries), value=values['integrated'],
                baseline=values['damaged'], methods=values, hidden_letters=missing,
                eligible_letters=sum(map(len, readings['clean'])),
                note='Predict translation cues after filling gaps, compared with leaving them blank. Hide the middle letter in every complete three-letter block within a segment. No translation text is provided at prediction time.')
