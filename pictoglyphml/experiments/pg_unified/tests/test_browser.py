from pathlib import Path
import json
import shutil
import subprocess
from unittest import TestCase, skipUnless

import numpy as np
import torch

from pictoglyphml.experiments.pg_unified import engine, browser, vision


class BrowserTests(TestCase):
    def test_intervals_resample_the_same_stone_sections_together(self):
        observations = {"rosetta-H": {"rosetta-H:1": [2, 2, 0, 2], "rosetta-H:2": [2, 0, 0, 0]},
                        "rosetta-G": {"rosetta-G:1": [2, -2, 0, 0], "rosetta-G:2": [2, 0, 0, 2]}}
        results = engine.uncertainty(observations)
        for values in results.values():
            np.testing.assert_allclose(values["shared"], [0., 0.], atol=1e-8)
            np.testing.assert_allclose(values["hard"], [0., 0.], atol=1e-8)
            np.testing.assert_allclose(values["soft"], [50., 50.])

    def test_threshold_and_lack_of_evidence(self):
        confidence = np.array([.51, .75, .77, .9])
        outcomes = dict(hard=np.array([False, True, True, True]), soft=np.array([True, False, True, True]))
        t = vision.threshold_for(outcomes, confidence)
        self.assertEqual(t, .55)
        self.assertTrue(vision.select(outcomes, confidence, t).all())
        with self.assertRaises(ValueError):
            vision.experiment(dict(train={"t": []}, calibration={"t": []}), dict(names=["t"], tokens={}))
        with self.assertRaises(ValueError):
            browser.render("", {})
        self.assertNotIn("</script><svg", browser.render("<!--VISION-->", {"unsafe": "</script><svg"}))

    @skipUnless(shutil.which("node"), "Optional Node parity test")
    def test_browser_visual_scores_match_pytorch_and_blank_abstains(self):
        torch.manual_seed(115)
        torch.set_num_threads(1)
        net = vision._network(3).eval(), 1.2
        joint = vision._network(9).eval(), 1.5
        x = torch.rand((1, 1, 24, 24))
        pixels = (x * 255).round()
        x = pixels / 255
        names = list("abc")
        spec = dict(names={k:k for k in names}, threshold=.65, weight=.25, router=vision._pack(net),
                    universal=vision._pack(joint), experts={k: vision._pack(net) for k in names},
                    tokens={k:names for k in names})
        data = json.dumps(dict(pixels=pixels.flatten().tolist(), spec=spec))
        code = (Path(vision.__file__).parent / "route.js").read_text()
        code += """
const {pixels, spec}=JSON.parse(require("fs").readFileSync(0, "utf8"));
const vision={test:spec};
console.log(JSON.stringify([imagePredict(spec.router,pixels),routeImage(pixels,"combined","test"),
    routeImage(pixels,"hard","test"), routeImage(new Array(576).fill(0),"soft","test")]));
"""
        out = subprocess.check_output(["node", "-e", code], input=data, text=True)
        logits, combined, hard, blank = json.loads(out)
        scores = vision._prob(net, x)[0]
        np.testing.assert_allclose(logits, scores, atol=1e-6)
        self.assertEqual(sum(r["active"] for r in hard["scripts"]), 1)
        self.assertEqual(sum(r["active"] for r in combined["scripts"]), 2)
        self.assertEqual(blank["status"], "abstain")
        routed = scores.copy()
        routed[routed.argmin()] = 0
        expected = .75*vision._prob(joint, x)[0] + .25*np.outer(routed/routed.sum(), scores).ravel()
        actual = [p["score"] for p in combined["predictions"]]
        np.testing.assert_allclose(actual, sorted(expected, reverse=True)[:5], atol=1e-6)
