import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pictoglyphml.experiments.pg_context_learning import explain


class EvidenceTests(unittest.TestCase):
    def test_votes_check_and_escape(self):
        sample = dict(classes=np.array(["Α","Β"]), targets=["Β"], truth=np.array([1]), combined=np.array([[1,0]]),
                      image=np.array([[0,1]]), log_prior=np.array([[-1.,-1.]]), image_vote=np.array([[3.,1.]]),
                      total_logit=np.array([[2.,0.]]), ids=["<example>"], catalogue_ids=[[1]], adjacent=[])
        metadata = dict(contribution_order=["log_prior","image_vote"], metadata_vocabulary=[None, ["material", "<test>"]])
        html = "".join(explain._examples(sample, metadata))
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("fixed <b>1</b>", html)
        sample["total_logit"][0,0] = 99.
        with self.assertRaisesRegex(ValueError,"do not reproduce"):
            list(explain._examples(sample,metadata))

    def test_word_tables_show_positions_and_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            row = dict(direction="GD", id="x", label="<name>", query="a", expected="b", d_index=3,
                       predictions=[[3,"b"],[4,"c"]], top1=.5)
            lines = [json.dumps(dict(row, method=m)) for m in ("position","linked","subword","subword_position")]
            (path/"word-probes.jsonl").write_text("\n".join(lines))
            explain.write(path,"P32","full")
            doc = (path/"evidence.html").read_text()
            self.assertIn("b [3] / c [4]", doc)
            self.assertIn("&lt;name&gt;", doc)
