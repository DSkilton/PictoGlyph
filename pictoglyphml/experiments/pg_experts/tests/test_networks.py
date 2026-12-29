import unittest

import torch
from torch.nn import functional as F

from pictoglyphml.experiments import attention_pilot
from pictoglyphml.experiments.pg_experts import networks


class GapNetworkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(119)
        self.inventories = {"indus": ["a", "b", "c"], "linear-a": ["a", "b"]}
        self.windows = torch.tensor([[-2, -2, -2, 0, 1, -1, -2, -2], [-2, 0, 1, 0, -1, 0, 1, -2]])

    def test_centre_projection_matches_earlier_full_attention(self):
        for heads, kv in attention_pilot.LAYOUTS.values():
            with self.subTest(heads=heads, kv=kv):
                old = attention_pilot.GapReader(self.inventories, heads, kv)
                current = networks.build(self.inventories, dict(heads=heads, kv_heads=kv))
                current.load_state_dict(old.state_dict(), strict=True)
                torch.testing.assert_close(current("indus", self.windows), old("indus", self.windows))

    def test_fixed_width_keeps_attention_parameter_budget(self):
        for width in (64, 128):
            sizes = set()
            for heads in (4, 8, 16, 32):
                model = networks.build(self.inventories, dict(width=width, heads=heads, rope=True, rms=True))
                sizes.add(sum(p.numel() for p in model.parameters()))
                self.assertEqual(model.attention.dim, width // heads)
                self.assertEqual(model("indus", self.windows).shape, (2, 3))
            self.assertEqual(len(sizes), 1)

    def test_rotary_offsets_are_signed_and_relative_to_the_gap(self):
        x = torch.randn(1, 1, 1, 8).expand(1, 1, 9, 8)
        y = networks.Rotary(8)(x)
        torch.testing.assert_close(y[..., 4, :], x[..., 4, :])
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        left, right = y[..., 3, :], y[..., 5, :]
        torch.testing.assert_close(left[..., 0] - right[..., 0], 2 * x[..., 4, 1] * torch.sin(torch.tensor(1.)))

    def test_latent_gradient_and_padding_mask(self):
        module = networks.GapAttention(64, 8, 2, rope=True, latent=True)
        self.assertEqual(module.compress.out_features, 16)
        states = torch.randn(2, 9, 64, requires_grad=True)
        mask = torch.tensor([[False, False, False, True, True, True, False, False, False], [True] * 9])
        module(states, mask).square().sum().backward()
        self.assertFalse(states.grad[~mask].any())
        self.assertTrue((states.grad[mask].norm(dim=-1) > 0).all())
        self.assertTrue(module.compress.weight.grad.norm() > 0)

    def test_sparse_dispatch_matches_dense_reference_and_trains_router(self):
        for mode, active in (("soft", 4), ("hard", 1), ("top2", 2)):
            with self.subTest(mode=mode):
                router = networks.RoutedFFN(16, mode)
                x = torch.randn(7, 16)
                probs, weights = router.routing(x)
                torch.testing.assert_close(weights.sum(-1), torch.ones(7))
                self.assertTrue((weights.count_nonzero(dim=-1) == active).all())
                self.assertTrue(torch.equal(probs.argmax(-1), weights.argmax(-1)))
                expected = router.shared(x) + sum(weights[:, i, None] * expert(x) for i, expert in enumerate(router.experts))
                result, penalty = router(x)
                torch.testing.assert_close(result, expected)
                self.assertTrue(penalty.requires_grad)
                result.square().mean().backward()
                self.assertTrue(router.router.weight.grad.norm() > 0)
                self.assertTrue(router.shared[0].weight.grad.norm() > 0)
                for i, expert in enumerate(router.experts):
                    self.assertEqual(bool(expert[0].weight.grad.norm()), bool(weights[:, i].any()))

    def exercise(self, device):
        config = dict(heads=32, kv_heads=4, rope=True, rms=True, latent=True, moe="top2")
        model = networks.build(self.inventories, config).to(device)
        scores = model("indus", self.windows.to(device))
        loss = F.cross_entropy(scores, torch.tensor([1, 2], device=device)) + model.aux_loss
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(model.embedding["linear-a"].weight.grad)
        self.assertIsNone(model.readout["linear-a"].weight.grad)
        grad = model.embedding["indus"].weight.grad
        self.assertFalse(grad[networks.PAD].any())
        self.assertTrue(grad[networks.UNKNOWN].any())
        replay = networks.build(self.inventories, config).to(device)
        replay.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(replay("indus", self.windows.to(device)), scores)

    def test_combined_reader_checkpoint_and_stream_isolation(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.exercise("cuda")

    def test_bad_config_and_nonmasked_inputs(self):
        for config in (dict(heads=0), dict(heads=3), dict(kv_heads=3), dict(heads=64, rope=True),
                       dict(moe="bad"), dict(latent=1), dict(width=0), dict(heads=True)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                networks.build(self.inventories, config)
        with self.assertRaises(ValueError):
            networks.build(self.inventories, {})("indus", torch.zeros(2, 9, dtype=torch.long))
