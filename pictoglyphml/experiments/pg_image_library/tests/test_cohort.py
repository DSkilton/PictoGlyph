import unittest
from collections import Counter
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from pictoglyphml.experiments.pg_image_library import cohort
from pictoglyphml.experiments.pg_image_library.tests import test_additional as benchmarks


def sample_panel(names=("letters", "variants")):
    splits = {split: {} for split in cohort.SPLITS}
    records = {split: {} for split in cohort.SPLITS}
    info = dict(records=records, names={k: k.title() for k in names}, tokens={k: ["a", "b", "c"] for k in names},
                sources={"omniglot": {}}, credit="Synthetic")
    for s, split in enumerate(cohort.SPLITS):
        n = 24 if split == "train" else 6
        for j, name in enumerate(names):
            samples = np.arange(n, dtype=np.uint8) + (1 + 25 * (s + j * 3))
            x = np.repeat(samples[:, None], 576, axis=1)
            y = np.arange(n) % 3
            splits[split][name] = x, y
            records[split][name] = [
                dict(parent=f"{split}:{i // (j + 1)}", member=f"{name}/{split}/{i}", sha256=sha256(row).hexdigest())
                for i, row in enumerate(x)]
    return splits, info


class CohortTests(unittest.TestCase):
    def test_cross_source_tile_filter_protects_validation_and_reindexes(self):
        splits, info = sample_panel()
        key = "letters"
        x, y = splits["train"][key]
        x[y == 1] = splits["validation"]["variants"][0][0]
        splits["calibration"][key][0][0] = splits["validation"]["variants"][0][1]
        splits["train"]["variants"][0][0] = splits["calibration"][key][0][1]
        splits, info = cohort.consolidate(splits, info)
        self.assertEqual(info["counts"]["validation"], {"letters": 6, "variants": 6})
        self.assertEqual(info["duplicate_tiles_removed"]["train"], {"letters": 8, "variants": 1})
        self.assertEqual(info["duplicate_tiles_removed"]["calibration"][key], 1)
        self.assertEqual(info["tokens"][key], ["a", "c"])
        self.assertEqual(splits["validation"][key][1].tolist(), [0, -1, 1, 0, -1, 1])
        self.assertEqual(splits["train"][key][1].tolist(), [0, 1] * 8)
        self.assertEqual(info["records"]["train"][key][1]["member"], "letters/train/2")
        self.assertFalse(info["reserved_test_evaluated"])

    def test_disjoint_source_hashes_and_local_parent_ids(self):
        for field, source in (("parent", "letters"), ("sha256", "variants")):
            splits, info = sample_panel()
            cohort._owners(info, splits)
            info["records"]["calibration"]["letters"][0][field] = info["records"]["train"][source][0][field]
            with self.assertRaisesRegex(ValueError, "identity crosses"):
                cohort._owners(info, splits)
        splits, info = sample_panel()
        info["records"]["validation"]["letters"].pop()
        with self.assertRaisesRegex(ValueError, "lengths"):
            cohort._owners(info, splits)
        del splits["train"]["letters"]
        with self.assertRaisesRegex(ValueError, "Missing source"):
            cohort._owners(info, splits)

    def test_degenerate_panels_and_invalid_training_labels(self):
        splits, info = sample_panel()
        splits["train"]["letters"][0][:] = splits["validation"]["letters"][0][0]
        with self.assertRaisesRegex(ValueError, "emptied"):
            cohort.consolidate(splits, info)
        splits, info = sample_panel()
        splits["train"]["letters"][1][0] = -1
        with self.assertRaisesRegex(ValueError, "training vocabulary"):
            cohort.consolidate(splits, info)

    def test_selected_uses_whole_groups_and_keeps_same_held_rows(self):
        splits, info = cohort.consolidate(*sample_panel())
        splits["train"]["variants"][1][:22] %= 2
        selected, subset = cohort.subset(splits, info, "selected")
        again, repeat = cohort.subset(splits, info, "selected")
        for name, (tiles, y) in selected["train"].items():
            self.assertEqual(set(y.tolist()), {0, 1, 2})
            self.assertEqual(len(tiles), subset["counts"]["train"][name])
            self.assertEqual(len(tiles), len(subset["records"]["train"][name]))
            self.assertLess(len(tiles), len(splits["train"][name][0]))
            np.testing.assert_array_equal(tiles, again["train"][name][0])
            self.assertEqual(subset["records"], repeat["records"])
            counts = Counter(row["parent"] for row in info["records"]["train"][name])
            kept = Counter(row["parent"] for row in subset["records"]["train"][name])
            self.assertTrue(all(counts[k] == count for k, count in kept.items()))
        self.assertEqual(Counter(selected["train"]["letters"][1].tolist()), {0: 2, 1: 2, 2: 2})
        for split in ("validation", "calibration"):
            self.assertIs(selected[split], splits[split])
            self.assertIs(subset["records"][split], info["records"][split])
        self.assertIs(cohort.subset(splits, info, "full")[0], splits)
        with self.assertRaisesRegex(ValueError, "arm"):
            cohort.subset(splits, info, "test")

    def test_local_benchmark_merges_with_background(self):
        example = benchmarks.AdditionalTests()
        example.setUp()
        self.addCleanup(example.doCleanups)
        example.release("devanagari")
        with patch.object(cohort, "background", return_value=sample_panel(("latin",))):
            splits, info = cohort.load(example.root, example.root, ["devanagari"], None, "four")
        self.assertEqual(set(info["names"]), {"latin", "devanagari"})
        self.assertEqual(set(info["sources"]), {"omniglot", "devanagari"})
        self.assertEqual(info["counts"]["validation"]["devanagari"], 2)
        self.assertEqual(info["sources"]["devanagari"]["details"]["reserved_unopened"], 2)
        selected, meta = cohort.subset(splits, info, "selected")
        cohort._owners(meta, selected)
