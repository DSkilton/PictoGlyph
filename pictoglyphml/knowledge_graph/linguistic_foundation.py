from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

VERSION = '17.0.0'
FILES = ('UnicodeData.txt', 'Scripts.txt', 'ScriptExtensions.txt', 'PropertyValueAliases.txt')
UCD_URL = 'https://www.unicode.org/Public/17.0.0/ucd/'
ARTEFACTS = (
    ('rosetta-ea24', 'Rosetta Stone', 'British Museum EA24', 'granodiorite', [('Egyptian', 'Egyptian hieroglyphs'), ('Egyptian', 'Demotic'), ('Ancient Greek', 'Greek')], 'https://www.britishmuseum.org/sites/default/files/2022-10/Hieroglyphs_unlocking_ancient_Egypt_large_print_guide_The_British_Museum.pdf'),
    ('behistun', 'Behistun inscription', 'UNESCO 1222', 'limestone', [('Old Persian', 'Old Persian cuneiform'), ('Elamite', 'Cuneiform'), ('Babylonian Akkadian', 'Cuneiform')], 'https://whc.unesco.org/en/list/1222/'),
    ('canopus-decree', 'Decree of Canopus (trilingual witnesses)', '', None, [('Egyptian', 'Egyptian hieroglyphs'), ('Egyptian', 'Demotic'), ('Ancient Greek', 'Greek')], 'https://egyptianmuseumcairo.eg/artefact-category/ptolemaic/'),
    ('karatepe-bilingual', 'Karatepe bilingual inscription', 'DEAPS 11466', None, [('Luwian', 'Anatolian hieroglyphs'), ('Phoenician', 'Phoenician')], 'https://deaps.osu.edu/text_objects/11466'),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(source):
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            result = {}
            for name in FILES:
                matches = [item for item in archive.infolist() if PurePosixPath(item.filename).name == name]
                if len(matches) != 1 or matches[0].file_size > 16 * 1024 * 1024:
                    raise ValueError(f'Expected one bounded member {name}: {source}')
                result[name] = archive.read(matches[0])
            return result
    direct = {name: source / name for name in FILES}
    if all(path.is_file() for path in direct.values()):
        return {name: path.read_bytes() for name, path in direct.items()}
    candidates = []
    for path in source.rglob('UnicodeData.txt'):
        if all((path.parent / name).is_file() for name in FILES):
            candidates.append(path.parent)
    if len(candidates) == 1:
        return read_inputs(candidates[0])
    if not candidates:
        archives = list(source.rglob('UCD.zip'))
        if len(archives) == 1:
            return read_inputs(archives[0])
    raise ValueError('Cannot select unique UCD files; pass the exact UCD.zip or extracted directory with --ucd')


def content_lines(text):
    for line in text.splitlines():
        body = line.split('#', 1)[0].strip()
        if body:
            yield [part.strip() for part in body.split(';')]


class Ranges:
    def __init__(self, text):
        values = []
        for span, value in content_lines(text):
            pieces = span.split('..')
            lo, hi = int(pieces[0], 16), int(pieces[-1], 16)
            if not 0 <= lo <= hi <= 0x10FFFF:
                raise ValueError(f'Invalid UCD range {span}')
            values.append((lo, hi, value))
        self.values = sorted(values)
        self.starts = [row[0] for row in self.values]
        for previous, current in zip(self.values, self.values[1:]):
            if previous[1] >= current[0]:
                raise ValueError('Overlapping UCD ranges')

    def get(self, cp, default):
        i = bisect.bisect_right(self.starts, cp) - 1
        if i >= 0 and cp <= self.values[i][1]:
            return self.values[i][2]
        return default


def characters(text):
    pending = None
    previous = -1
    for row in content_lines(text):
        if len(row) != 15:
            raise ValueError('Unexpected UnicodeData field count')
        cp = int(row[0], 16)
        if not previous < cp <= 0x10FFFF:
            raise ValueError('UnicodeData is not ordered')
        previous = cp
        name = row[1]
        if name.endswith(', First>'):
            if pending:
                raise ValueError('Nested range')
            pending = (cp, row)
        elif name.endswith(', Last>'):
            if not pending or pending[1][1][:-8] != name[:-7] or pending[1][2:] != row[2:]:
                raise ValueError('Unmatched UnicodeData range')
            lo, first = pending
            for point in range(lo, cp + 1):
                yield point, first, '', first[1][1:-8]
            pending = None
        else:
            if pending:
                raise ValueError('Interrupted range')
            yield cp, row, name if not name.startswith('<') else '', name if name.startswith('<') else ''
    if pending:
        raise ValueError('Incomplete UnicodeData range')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare(source, out):
    raw = read_inputs(source)
    texts = {name: data.decode('utf-8-sig') for name, data in raw.items()}
    for name in FILES[1:]:
        if not re.search(rf'^#\s*{re.escape(name[:-4])}-{re.escape(VERSION)}\.txt\s*$', texts[name], re.M):
            raise ValueError(f'Expected Unicode {VERSION} version header in {name}')
    aliases = {}
    for row in content_lines(texts['PropertyValueAliases.txt']):
        if row[0] == 'sc' and len(row) >= 3:
            for value in row[1:]:
                aliases[value] = row[2]
    scripts = Ranges(texts['Scripts.txt'])
    extensions = Ranges(texts['ScriptExtensions.txt'])
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (out / 'unicode-sign-candidates.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['candidate_id','codepoint','unicode_name','range_label','general_category','script','script_extensions','combining_class','bidi_class','decomposition','ucd_version','canonical_mapping_status','training_approved'])
        for cp, row, name, range_label in characters(texts['UnicodeData.txt']):
            category = row[2]
            if category[0] not in 'LMN':
                continue
            script = scripts.get(cp, 'Unknown')
            ext = extensions.get(cp, '')
            ext_names = ' '.join(aliases[code] for code in ext.split()) if ext else script
            identity = f'U+{cp:04X}'
            writer.writerow([f'unicode:{identity}',identity,name,range_label,category,script,ext_names,row[3],row[4],row[5],VERSION,'PENDING_NAMESPACE_MAPPING',False])
            counts[script] += 1
    artefacts = []
    for key, label, ref, material, inscriptions, url in ARTEFACTS:
        artefacts.append({'candidate_id': f'translation-key:{key}', 'kind': 'ParallelTextWitnessGroup' if key == 'canopus-decree' else 'TranslationKeyArtefact', 'label': label, 'external_reference': ref, 'physical_material': material, 'inscription_candidates': [{'language': language, 'script': script} for language, script in inscriptions], 'source_url': url, 'status': 'SOURCE_CATALOGUE_CANDIDATE', 'alignment_status': 'NOT_ACQUIRED', 'image_rights_status': 'NOT_REVIEWED', 'training_approved': False})
    write_json(out / 'translation-key-candidates.json', artefacts)
    with (out / 'script-coverage.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['script','unicode_letter_mark_number_candidates'])
        writer.writerows(sorted(counts.items(), key=lambda x: (-x[1], x[0])))
    summary = {'status': 'LINGUISTIC_FOUNDATION_CANDIDATES_COMPLETE', 'unicode_version': VERSION, 'ucd_source': str(source.resolve()), 'source_url': UCD_URL, 'input_sha256': {name: digest(data) for name, data in raw.items()}, 'character_candidates': sum(counts.values()), 'script_property_values': len(counts), 'translation_key_candidates': len(artefacts), 'training_approved': False, 'limitations': ['Unicode character properties are not language assignments, glyph images, or canonical historical sign equivalences.', 'Only letter, mark and number categories included; multi-codepoint graphemes and unencoded signs not covered.', 'Algorithmic range names are left blank rather than invented.', 'No image generation, text alignment, rights approval, graph or database mutation. Candidate IDs must be reconciled with existing nodes.']}
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Stage version-pinned Unicode and translation-key catalogue candidates')
    parser.add_argument('--ucd', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.ucd.resolve(strict=True), args.output.resolve())


if __name__ == '__main__':
    main()
