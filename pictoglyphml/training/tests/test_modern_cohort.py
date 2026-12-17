import unittest
from pictoglyphml.datasets.modern_cohort import Character, parse_member, plan


class ModernCohortTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_member('DevanagariHandwrittenCharacterDataset/Test/character_10_yna/10544.png'), ('test', 'character_10_yna'))
        self.assertEqual(parse_member('DevanagariHandwrittenCharacterDataset/Train/digit_0/12.png'), ('train', 'digit_0'))
        with self.assertRaises(ValueError):
            parse_member('../Train/digit_0/12.png')

    def test_test_never_enters_training(self):
        rows = [Character('train-a', 'train', 'a', 'x'), Character('test-a', 'test', 'a', 'x')]
        result = {r.member: (part, flags) for r, part, flags in plan(rows, {'x'}, set(), 2026)}
        self.assertEqual(result['test-a'], ('test', ''))
        self.assertIn('PUBLISHER_TEST_ALIAS', result['train-a'][1])
        self.assertEqual(result['train-a'][0], 'excluded')

    def test_conflicts_excluded(self):
        rows = [Character('a', 'train', 'a', 'x'), Character('b', 'test', 'b', 'x')]
        for _, partition, flags in plan(rows, set(), set(), 2026):
            self.assertEqual(partition, 'excluded')
            self.assertIn('LABEL_CONFLICT', flags)

    def test_forbidden_and_cross_collection(self):
        rows = [Character('a', 'train', 'a', 'x'), Character('b', 'train', 'b', 'y')]
        result = plan(rows, {'x'}, {'y'}, 2026)
        self.assertTrue(all(part == 'excluded' for _, part, _ in result))
        self.assertIn('KNOWN_RESERVED_OR_REVIEW_HASH', result[0][2])
        self.assertIn('CROSS_COLLECTION_ALIAS_REVIEW', result[1][2])

    def test_deterministic_grouped_hash_split(self):
        rows = [Character(str(i), 'train', 'a', str(i)) for i in range(20)]
        rows.append(Character('duplicate', 'train', 'a', '1'))
        result = plan(rows, set(), set(), 2026)
        self.assertEqual(result, plan(list(reversed(rows)), set(), set(), 2026))
        self.assertEqual(sum(part == 'validation' for _, part, _ in result), 2)
        self.assertEqual(sum(part == 'train' for _, part, _ in result), 18)
        self.assertEqual(sum(part == 'excluded' for _, part, _ in result), 1)
