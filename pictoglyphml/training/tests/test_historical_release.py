from collections import Counter
from pictoglyphml.datasets.historical_release import ARCHIVE, COLLECTION, candidates, split


def row(i, group='123', flags='', identity='あ'):
    return dict(collection=COLLECTION, sha256=f'{i:064x}', training_approved='false', review_flags=flags, annotation_status='PUBLISHER_FOLDER_MATCH_PENDING_ELIGIBILITY', member=f'Jibo Data - Unicode/U+3042/U+3042/U+3042_{group}_00001_1_X{i}_Y1.jpg', archive=ARCHIVE, group_candidate=group, identity_candidate=identity)


def test_candidate_filter():
    rows, excluded = candidates([row(1), row(2, flags='FLAG'), row(3, identity='い'), row(4)], {f'{4:064x}'})
    assert len(rows) == 1 and rows[0]['training_approved'] == 'false'
    assert excluded == {'flagged_or_reserved': 2, 'unverified_identity_or_group': 1}


def test_group_split():
    rows = [dict(group=str(g), label=str(c)) for g in range(20) for c in range(4)]
    groups = split(rows)
    assert Counter(r['partition'] for r in rows) == {'train': 64, 'validation': 8, 'test': 8}
    assert len(set().union(*(set(v) for v in groups.values()))) == 20
    assert all(len({r['partition'] for r in rows if r['group'] == str(g)}) == 1 for g in range(20))
    assert groups == split(rows)
