import importlib.util
import unittest

if importlib.util.find_spec('torch'):
    import torch
    from pictoglyphml.experiments.pg_spatial_research.restore import damaged
    from pictoglyphml.experiments.pg_spatial_research.robustness.masks import SHAPES, mask_damage


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch unavailable')
class MaskTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([9, 22, 505, 6])
        self.target = torch.linspace(0, 1, len(self.ids) * 64 * 64).reshape(-1, 1, 64, 64)

    def test_original_square_budget_and_visible_pixels(self):
        for ratio in (.25, .4, .6):
            observed, square = damaged(self.target, self.ids, 8021, ratio)
            for shape in SHAPES:
                with self.subTest(shape=shape, ratio=ratio):
                    result, mask = mask_damage(self.target, self.ids, 8021, ratio, shape)
                    self.assertTrue(torch.equal(mask.sum((1, 2, 3)), square.sum((1, 2, 3))))
                    self.assertTrue(((mask == 0) | (mask == 1)).all())
                    self.assertTrue(torch.equal(result, self.target.masked_fill(mask.bool(), 0)))
                    if shape == 'square':
                        self.assertTrue(torch.equal(observed, result))
                        self.assertTrue(torch.equal(square, mask))

    def test_replay_independent_of_batch_order_and_ink(self):
        selection = [2, 0]
        target = self.target[..., :50, :]
        for shape in SHAPES:
            _, full = mask_damage(target, self.ids, 8021, .4, shape)
            _, partial = mask_damage(1 - target[selection], self.ids[selection], 8021, .4, shape)
            _, changed = mask_damage(target, self.ids, 8022, .4, shape)
            self.assertTrue(torch.equal(full[selection], partial))
            self.assertFalse(torch.equal(full, changed))
            if shape != 'square':
                _, smaller = mask_damage(target, self.ids, 8021, .25, shape)
                self.assertTrue((smaller <= full).all())

    def test_irregular_shapes_are_distinct(self):
        masks = {s: mask_damage(self.target, self.ids, 8021, .25, s)[1][:, 0] for s in SHAPES}
        self.assertEqual(len({m.numpy().tobytes() for m in masks.values()}), 5)
        for edge in masks['edge']:
            self.assertTrue(any(line.all() for line in (edge[0], edge[-1], edge[:, 0], edge[:, -1])))
        for crack in masks['crack']:
            self.assertTrue(crack.any(0).all() or crack.any(1).all())

        def transitions(m):
            return m.diff(dim=1).abs().sum((1, 2)) + m.diff(dim=2).abs().sum((1, 2))

        self.assertTrue((transitions(masks['scratch']) > transitions(masks['crack'])).all())
        self.assertTrue((transitions(masks['erosion']) > transitions(masks['square'])).all())

    def test_unknown_family_ratio_and_bad_ids(self):
        for ids, ratio, shape in ((self.ids, .4, 'other'), (self.ids, 1, 'edge'), (self.ids[:2], .4, 'crack')):
            with self.assertRaises(ValueError):
                mask_damage(self.target, ids, 8021, ratio, shape)
