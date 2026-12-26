from __future__ import annotations

import argparse
import json
from pathlib import Path

from pictoglyphml.configuration import learning as C
from .records import ObservationInput, validate_release
from .tokenizers import METHODS, MetadataTokenizer


def compare(records, output, vocab_size=256, max_length=128, include_description=False):
    records = list(records)
    validate_release(records)
    validation = [r for r in records if r.partition == 'validation']
    if not validation:
        raise ValueError('Validation records required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for method in METHODS:
        tok = MetadataTokenizer(method, vocab_size, max_length, include_description).fit(records)
        tok.save(output / f'{method}.json')
        encoded = [tok.encode(r.metadata) for r in validation]
        lengths = [sum(e['mask']) for e in encoded]
        total = sum(lengths)
        unknown = sum(t == 1 for e in encoded for t, valid in zip(e['tokens'], e['mask']) if valid)
        cats = [c for e in encoded for c in e['categories']]
        known_cats = [c for c in cats if c != 0]
        report[method] = {'validation_records': len(encoded), 'actual_text_vocab_size_including_special_tokens': tok.text_vocab_size, 'category_dictionary_sizes_including_special_tokens': tok.category_sizes, 'mean_retained_tokens': total / len(encoded), 'unknown_token_fraction': unknown / total if total else None, 'unknown_nonmissing_category_fraction': sum(c == 1 for c in known_cats) / len(known_cats) if known_cats else None, 'truncated_fraction': sum(e['truncated'] for e in encoded) / len(encoded), 'training_sha256': tok.state['training_sha256']}
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description='Compare training-fitted metadata tokenizers on validation observations only')
    parser.add_argument('--observations', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--vocab-size', type=int, default=256)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--include-reviewed-description', action='store_true')
    args = parser.parse_args()
    records = [ObservationInput.from_json(line) for line in args.observations.read_text(encoding='utf-8').splitlines() if line.strip()]
    print(json.dumps(compare(records, args.output or C.new_output(prefix="metadata-comparison"), args.vocab_size, args.max_length, args.include_reviewed_description), indent=2))


if __name__ == '__main__':
    main()
