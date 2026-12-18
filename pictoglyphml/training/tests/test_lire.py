import pytest

from pictoglyphml.training.sequence.lire import normalise, prepare, year


def row(identifier, text='ABCD EFGH IJKL', uri=None, start=-50, end=50, material='NULL'):
    return {'LIST-ID': identifier, 'EDCS-ID': None, 'EDH-ID': None, 'trismegistos_uri': uri, 'language': 'L', 'clean_text_conservative': text, 'province_label_clean': 'Roma', 'material_clean': material, 'not_before': start, 'not_after': end}


def test_transitive_grouping_through_excluded_row():
    rows = [row('1', uri='a'), row('2', 'ZZZZ YYYY XXXX', uri='a', start=99, end=1), row('3', 'ZZZZ YYYY XXXX')]
    candidates, report = prepare(rows)
    assert len(candidates) == 2
    assert candidates[0]['provisional_group'] == candidates[1]['provisional_group']
    assert report['reasons'] == {'missing_or_invalid_interval': 1}


def test_normalised_text_group_and_missing_context():
    candidates, report = prepare([row('1'), row('2', 'abcd efghijkl')])
    assert report['provisional_groups'] == 1
    assert candidates[0]['context']['material'] is None
    assert all(r['training_approved'] is False and r['reading_order_verified'] is False and 'partition' not in r for r in candidates)


@pytest.mark.parametrize('value', ['A[B]C', 'A lt B gt C', 'NULL', 'AB-CE', 'ABC123', None])
def test_conservative_filter(value):
    assert normalise(value) is None


def test_dates_and_duplicate_ids():
    assert year('-50.0') == -50
    assert year('nan') is None
    assert year('4.5') is None
    with pytest.raises(ValueError, match='repeated LIST-ID'):
        prepare([row('1'), row('1')])
