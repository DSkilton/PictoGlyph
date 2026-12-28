from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from pictoglyphml.experiments.pg_unified import handwriting as hw


def sample(i, x=0):
    image = Image.new("L", (105, 105), 255)
    pen = ImageDraw.Draw(image)
    pen.line((x+8, 15, x+10+i, 85, x+68, 80), fill=0, width=4)
    out = BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


class HandwritingTests(unittest.TestCase):
    def test_split_and_opaque_character_ids(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "images_background.zip"
            with ZipFile(path, "w") as archive:
                for i in range(1, 21):
                    archive.writestr(f"images_background/Latin/character01/0683_{i:02d}.png", sample(i))
            with patch.multiple(hw, SIZE=path.stat().st_size, SHA256=sha256(path.read_bytes()).hexdigest(),
                                ALPHABETS={"latin": hw.ALPHABETS["latin"][:2] + (1,)}):
                splits, info = hw.load(path)
                self.assertEqual(info["tokens"], {"latin": ["character01"]})
                self.assertFalse(info["writer_disjoint_verified"])
                self.assertFalse(info["reserved_test_evaluated"])
                self.assertIn("Copyright (c) 2015 Brenden Lake", info["credit"])
                json.dumps(info)
                for split, suffixes in zip(("train", "calibration", "validation"),
                                           (range(1, 13), range(13, 17), range(17, 21)), strict=True):
                    x, y = splits[split]["latin"]
                    self.assertEqual(x.shape, (len(suffixes), 576))
                    self.assertEqual(x.dtype, np.uint8)
                    self.assertTrue(np.all(y == 0))
                    self.assertEqual(info["suffixes"][split], list(suffixes))
                    np.testing.assert_array_equal(x[0], hw._pixels(sample(suffixes[0]), split, {}))
                path.write_bytes(bytes(hw.SIZE))
                with self.assertRaisesRegex(ValueError, "checksum"):
                    hw.load(path)

    def test_padding_and_duplicate_guards(self):
        seen = {}
        pixels = hw._pixels(sample(4), "train", seen).reshape(24, 24)
        self.assertGreater(pixels.max(), 0)
        self.assertFalse(pixels[[0, 1, -2, -1]].any())
        self.assertFalse(pixels[:, [0, 1, -2, -1]].any())
        for translated in (0, 12):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                hw._pixels(sample(4, translated), "validation", seen)

    @unittest.skipUnless(os.getenv("PG_OMNIGLOT_BACKGROUND"), "Set PG_OMNIGLOT_BACKGROUND to verify the archive")
    def test_pinned_background(self):
        splits, info = hw.load(os.environ["PG_OMNIGLOT_BACKGROUND"])
        self.assertEqual(list(map(len, info["tokens"].values())), [26, 24, 33, 52])
        for split, expected in (("train", 1620), ("calibration", 540), ("validation", 540)):
            self.assertEqual(sum(len(y) for _, y in splits[split].values()), expected)
            for name, (x, y) in splits[split].items():
                self.assertEqual(x.shape, (len(y), 576))
                self.assertEqual(np.unique(y).size, len(info["tokens"][name]))
