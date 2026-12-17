import csv
import json

import pytest

from pictoglyphml.datasets.catalogue_context import CatalogueTable, FIELDS, publication_year, run


def fixture(identifier='100241706'):
    return f'<table><tr><th>国文研書誌ID</th><td>{identifier}</td></tr><tr><th>統一書名</th><td>虚南留別志</td></tr><tr><th>刊写の別</th><td>刊</td></tr><tr><th>出版表連番 書肆 刊年 出版表部編等</th><td><table><tr><td>1</td><td>丁子屋〈東都〉</td><td>天保５</td></tr></table></td></tr></table>'.encode()


def template(path, partition='train'):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({'group':'classical-hiragana:100241706','partition':partition})


def test_dates():
    assert publication_year('1 丁子屋〈東都〉 天保５') == 1834
    assert publication_year('嘉永５') == 1852
    assert publication_year('天保５頃') is None
    assert publication_year('天保５ 嘉永５') is None
    assert publication_year('天保99') is None


def test_identifier():
    parser = CatalogueTable()
    parser.feed(fixture().decode())
    assert parser.metadata('100241706')['刊写の別'] == '刊'
    with pytest.raises(ValueError):
        parser.metadata('100241707')


def test_review(tmp_path):
    source = tmp_path / 'template.csv'
    template(source)
    output = tmp_path / 'output'
    run(source, output, lambda url: fixture(), 0)
    with (output/'manuscript-review-candidates.csv').open(encoding='utf-8-sig') as stream:
        row = next(csv.DictReader(stream))
    assert row['date_start'] == '1834'
    assert row['representation'] == 'printed_text'
    assert row['region'] == row['material'] == row['reviewer'] == ''
    assert json.loads((output/'summary.json').read_text())['training_approved'] is False


def test_holdout(tmp_path):
    source = tmp_path / 'template.csv'
    template(source, 'test')
    with pytest.raises(ValueError):
        run(source, tmp_path/'output', lambda url: pytest.fail('Unexpected fetch'), 0)


def test_unresolved(tmp_path):
    source = tmp_path/'template.csv'
    template(source)
    output = tmp_path/'output'
    run(source, output, lambda url: fixture('wrong'), 0)
    assert json.loads((output/'summary.json').read_text())['unresolved'] == 1
