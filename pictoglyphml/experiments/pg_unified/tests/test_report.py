from copy import deepcopy
import unittest

from pictoglyphml.experiments.pg_unified import report


def sample():
    task = dict(n=80, parents=12, unsupported=2, top1=.4, counts=.34, specialist=.36, soft=.42, hard=.4,
                frequency=.15, no_metadata=.39, macro_parent=.38, counts_macro_parent=.29,
                top5=.66, specialist_top5=.62, counts_top5=.54, soft_top5=.68, hard_top5=.66,
                weight=.25, route="shared", calibration_n=46)
    stream = dict(unit="sign", script="linear-a", train_parents=50, validation_parents=14, train_tokens=966,
                  validation_tokens=218, vocabulary=30, fit_queries=1123, next=task, missing=dict(task, n=55))
    second = dict(stream, unit="word", script="demotic", next=dict(task, n=20, top1=.8, soft=.76))
    answer = dict(token="AB2", probability=.472, frequency=30, after_left=8, before_right=4)
    example = dict(corpus="linear-a", left=["AB81"], right=[], predictions=[answer])
    return dict(device="cpu", seed=17, epochs=6, parameters=440, training_examples=2246,
                streams={"linear-a": stream, "rosetta-D": second},
                examples=[example, dict(example, right=["AB3"])], transfer=dict(corpus="linear-a", next=.35, missing=.36))


class ReportTests(unittest.TestCase):
    def test_task_controls_scores_and_examples(self):
        data = sample()
        original = deepcopy(data)
        page = report.render(data)
        self.assertEqual(original, data)
        for task in ("next", "missing"):
            self.assertIn(f'aria-controls="{task}"', page)
            self.assertIn(f'id="{task}"', page)
        self.assertIn('title="Shared · 60.00%"', page)
        self.assertIn('title="Shared · 48.00%"', page)
        self.assertIn('title="Soft · 59.00%"', page)
        self.assertIn('title="Soft · 48.80%"', page)
        self.assertIn("− shared", page)
        self.assertIn("-4.00 pp", page)
        self.assertIn("25.00%", page)
        self.assertEqual(page.count("<th>Right</th>"), 1)
        self.assertEqual(page.count("AB81"), 2)
        self.assertIn("no weight updates from Linear A", page)
        self.assertIn("Rosetta · Demotic", page)

    def test_html_escaping_and_local_only(self):
        data = sample()
        attack = '</script><svg onload="alert(1)">'
        data["streams"][attack] = data["streams"].pop("rosetta-D")
        data["examples"][0]["predictions"][0]["token"] = attack
        data["examples"][0]["left"] = [attack]
        page = report.render(data)
        self.assertNotIn(attack, page)
        self.assertIn("&lt;/script&gt;&lt;svg", page)
        self.assertEqual(page.count("<script>"), 1)
        self.assertNotIn("https://", page)
        self.assertIn("default-src 'none'", page)

    def test_absent_tasks_and_calibration(self):
        data = sample()
        data.pop("transfer")
        data.pop("examples")
        for item in data["streams"].values():
            item["missing"].update(n=0, top1=None, soft=None)
            item["next"].update(calibration_n=0, weight=0.0)
        page = report.render(data)
        self.assertIn("No validation queries were eligible", page)
        self.assertIn("Too little calibration evidence", page)
        self.assertNotIn("Soft gate example", page)
