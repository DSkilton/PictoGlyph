import json
import unittest
import zipfile
from argparse import Namespace
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pictoglyphml.experiments.pg_contextual_research import comparisons, conditioning, isicily, readings, sequence
from pictoglyphml.experiments.pg_contextual_research import __main__ as cli


def example(tag, text='ΓΑ', language='grc', extra='', date='-0500'):
    return isicily.parse(f"""<TEI xmlns="http://www.tei-c.org/ns/1.0">
      <licence target="{isicily.LICENSE}"/><origin>
      <origPlace><placeName type="modern" ref="foo">Example</placeName></origPlace>
      <origDate datingMethod="#julian" notBefore-custom="{date}" notAfter-custom="0008"/></origin>
      <div type="edition" subtype="primary" xml:lang="{language}"><ab>{text}</ab></div>
      <div type="edition" subtype="simple-lemmatized">ΖΕΥΣ</div>{extra}</TEI>""", tag)


def fixture():
    rows = []
    for i in range(30):
        side = 'train' if i < 20 else 'validation'
        early = i % 2
        segment = 'αβα' if early else 'αγα'
        text = segment * 3
        rows.append(dict(group=str(i), split=side, tokens=list(text), ordered=True, sequences=[list(text)],
                         date_min=0 if early else 400, date_max=100 if early else 500, region='X' if early else 'Y',
                         material='stone', date_basis='inscription', region_basis='recorded', source='fixture',
                         expansions=[('α', segment, str(i))], script='Greek',
                         paired=[('αβγ', 'abg', str(i))]))
    return rows


class ContextTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def test_only_primary_visible_text(self):
        item = example('a', 'Ά<lb/>ζ<gap/>η<unclear>Τ</unclear>θ<choice><orig>ν</orig><reg>ξ</reg></choice>'
                       '<placeName>Ρώμη</placeName><num>Ζ</num><supplied>ΦΩ</supplied>'
                       '<expan><abbr>Κ</abbr><ex>αι</ex></expan>')
        self.assertEqual(item['sequences'], ['α', 'ζ', 'η', 'θν', 'κ'])
        self.assertEqual(item['expansions'], [('κ', 'και', 'a')])
        self.assertEqual((item['region'], item['date_min'], item['date_max']), ('Example', -500, 8))

    def test_no_guessed_intervals_or_supplied_targets(self):
        part = '<expan><abbr>Κ</abbr><ex>αι</ex></expan>'
        item = example('a', 'ΓΑ' + f'<supplied>{part}</supplied><placeName>{part}</placeName>' +
                       part.replace('<ex>', '<ex cert="low">'), date='1900')
        self.assertFalse(item['expansions'])
        self.assertIsNone(item['date_min'])
        self.assertEqual(example('b', language='la'), 'outside_selected_editions')

    def test_reject_changed_snapshot_or_other_licence(self):
        path = self.path / 'fake.zip'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('inscriptions/ISic001.xml', '<TEI/>')
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            isicily.load(path)
        self.assertEqual(isicily.parse('<TEI/>', 'a'), 'other_licence')

    def test_matching_segments_required(self):
        def parse(other):
            return example('a', 'ΜΑ<gap/>Γ', 'scx-Grek',
                           f'<div type="edition" subtype="transliteration" xml:lang="scx-Latn">{other}</div>')
        self.assertEqual(parse('MA<gap/>G')['paired'], [('μαγ', 'mag', 'a')])
        self.assertEqual(parse('MAG')['paired'], [])

    def test_alias_and_similar_text_components_are_transitive(self):
        records = [example('a', 'ΑΒΓΔΕΖΗΘΙΚΛ'), example('b', 'ΑΒΓΔΕΖΗΘΙΚΜ'), example('c', 'ΜΑ'), example('d', 'ΜΑ')]
        records[1]['aliases'] = records[2]['aliases'] = [('TM', '1')]
        groups = isicily._components(records)
        self.assertEqual(list(groups), ['a'])
        self.assertEqual(len(groups['a']), 4)

    def test_context_ablation_and_unseen_controls(self):
        data = fixture()
        data[-1].update(tokens=list('αγαγαγ'), sequences=[list('αγαγαγ')])
        result = conditioning.evaluate(data, 17)
        seq = sequence.run(data, self.path, 17)['P8']['missing']
        self.assertEqual(result['absent_top1'], seq['observed']['top1'])
        self.assertEqual(result['unseen_absent_top1'], seq['unseen_segments']['observed']['top1'])
        self.assertGreater(result['known']['top1'], result['absent_top1'])
        self.assertEqual(result['unseen_positions'], 4)

    def test_unseen_abbreviation_and_references(self):
        data = fixture()
        data[-1]['expansions'] = [('Ω', 'Ω', '29')]
        result = readings.evaluate(data, self.path, 17)
        self.assertEqual(result['n'], 10)
        self.assertEqual(result['top1'], .9)
        self.assertEqual(result['accepted']['n'], 9)
        rows = [json.loads(line) for line in (self.path / 'editorial-readings.jsonl').read_text().splitlines()]
        self.assertEqual(rows[-1]['decision'], 'abstain')
        self.assertTrue(all(int(w['group']) < 20 for r in rows for c in r['candidates'] for w in c['witnesses']))

    def test_time_cut_and_aligned_correspondences(self):
        data = fixture()
        data[-1].update(date_min=0, date_max=1000)
        result = comparisons.temporal(data, self.path, 17)
        self.assertEqual(result['group_counts'], [10, 10, 4, 5])
        self.assertEqual(result['cutoff'], 250)
        self.assertEqual(comparisons.correspondence(data, self.path, 17)['top1'], 1)
        data[-1]['split'] = 'test'
        with self.assertRaises(ValueError):
            comparisons.correspondence(data, self.path, 17)

    def test_native_profiles_and_low_support(self):
        data = fixture()
        for row in data:
            row['sequences'] = [list('αβαβγγγγ' * 6)]
            row['tokens'] = row['sequences'][0]
        self.assertEqual(comparisons.parallels(data, data, self.path, 17)['checked'], 3)
        self.assertEqual(comparisons.parallels(data, [], self.path, 17)['status'], 'BLOCKED_DATA')

    def test_pipeline_resume_and_checksum(self):
        out = self.path / 'out'
        args = Namespace(output=out, seed=17, research_root=self.path, cache=self.path / 'cache',
                         sources=['sicily', 'lire', 'hiragana'], offline=True, resume=False)
        def source(name, *_):
            rows = fixture()
            if name == 'hiragana':
                for row in rows:
                    row.update(ordered=False, expansions=[])
            corpora = {'sicily-greek': rows, 'sicily-paired': rows} if name == 'sicily' else {name: rows}
            return corpora, {'credit': '<script>unsafe</script>'}
        with patch.object(cli, '_source', side_effect=source), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(cli.run(args), 0)
            self.assertNotIn('<script>', (out / 'index.html').read_text())
            status = json.loads((out / 'summary.json').read_text())
            self.assertFalse(status['reserved_test_evaluated'])
            self.assertEqual(status['runs']['hiragana']['P8']['status'], 'NOT_APPLICABLE')
            with self.assertRaises(FileExistsError):
                cli.run(args)
            args.resume = True
            with patch.object(cli, '_study', side_effect=AssertionError('unexpected retraining')):
                self.assertEqual(cli.run(args), 0)
            (out / 'lire' / 'catalogue.jsonl').write_text('changed')
            self.assertEqual(cli.run(args), 1)
            self.assertIn('lire', json.loads((out / 'summary.json').read_text())['errors'])
            args.seed = 18
            with self.assertRaisesRegex(ValueError, 'changed'):
                cli.run(args)

    def test_offline_failure_does_not_download(self):
        with patch.object(isicily, 'urlopen') as request, self.assertRaises(FileNotFoundError):
            cli._source('sicily', self.path, self.path, True)
        request.assert_not_called()
