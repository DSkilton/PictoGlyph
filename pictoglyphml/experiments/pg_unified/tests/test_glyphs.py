import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageFont

from pictoglyphml.experiments.pg_unified import glyphs


ROOT = Path("/usr/share/fonts/truetype/noto")


def _bundle():
    return dict(memories={name: dict(vocab={"b": 0, "unknown": 1, "?": 2, "a": 3})
                          for name in (*glyphs.FONTS, "ignored")})


def _font(path):
    return ImageFont.load_default(), {ord("a"), ord("b")}, {"file": path.name}


class GlyphTests(unittest.TestCase):
    @patch.object(glyphs, "_font", _font)
    def test_independent_splits_labels_coverage_and_padding(self):
        bundle = _bundle()
        splits, info = glyphs.render(bundle, ROOT)
        self.assertEqual(info, json.loads(json.dumps(info)))
        self.assertEqual(set(splits), {"train", "calibration", "validation"})
        self.assertEqual(bundle, _bundle())
        unique = set()
        for split, count in {"train": 40, "calibration": 6, "validation": 8}.items():
            self.assertEqual(set(splits[split]), set(glyphs.FONTS))
            for corpus, (pixels, labels) in splits[split].items():
                self.assertEqual(info["coverage"][corpus], dict(vocabulary=4, rendered=2, missing=["unknown", "?"]))
                self.assertEqual(pixels.shape, (count * 2, 576))
                self.assertEqual(pixels.dtype, np.uint8)
                self.assertTrue(np.issubdtype(labels.dtype, np.integer))
                np.testing.assert_array_equal(np.bincount(labels), [count, 0, 0, count])
                images = pixels.reshape(-1, 24, 24)
                self.assertTrue(images.any(axis=(1, 2)).all())
                np.testing.assert_array_equal(images, np.pad(images[:, 2:-2, 2:-2], ((0, 0), (2, 2), (2, 2))))
                for row in pixels:
                    self.assertNotIn(row.tobytes(), unique)
                    unique.add(row.tobytes())

    @patch.object(glyphs, "_font", _font)
    def test_reproducible_and_no_invented_labels(self):
        bundle = _bundle()
        bundle["memories"]["coptic"]["vocab"] = {"??": 0}
        first, info = glyphs.render(bundle, ROOT)
        again, check = glyphs.render(bundle, ROOT)
        self.assertEqual(info, check)
        for split, streams in first.items():
            self.assertEqual(streams["coptic"][0].shape, (0, 576))
            for corpus, (pixels, labels) in streams.items():
                np.testing.assert_array_equal(pixels, again[split][corpus][0])
                np.testing.assert_array_equal(labels, again[split][corpus][1])

    @patch.object(glyphs, "_font", _font)
    def test_never_silently_accept_blank_or_duplicate_variants(self):
        for ink in [0, 128]:
            with patch.object(glyphs, "_variation", return_value=np.full(576, ink, dtype=np.uint8)):
                with self.assertRaisesRegex(ValueError, "Insufficient unique"):
                    glyphs.render(_bundle(), ROOT)

    @unittest.skipUnless(all((ROOT / p).is_file() for p in glyphs.FONTS.values()), "Needs four Noto fonts")
    def test_real_scripts_and_font_provenance(self):
        vocab = {"sicily-greek": "α", "coptic": "ⲁ", "egyptian-tomb-texts": "𓀀", "cuneiform": "𒀀"}
        bundle = dict(memories={name: dict(vocab={"\U0010ffff": 0, sign: 1}) for name, sign in vocab.items()})
        splits, info = glyphs.render(bundle, ROOT)
        for name in vocab:
            self.assertEqual(info["coverage"][name]["missing"], ["\U0010ffff"])
            self.assertEqual(len(info["fonts"][name]["sha256"]), 64)
            self.assertTrue(info["fonts"][name]["credit"])
            self.assertTrue(np.all(splits["validation"][name][1] == 1))
