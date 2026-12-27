import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pictoglyphml.experiments.pg_translation_research import transfer


def fixture():
    genres = ["legal", "funerary", "building", "funerary", "building", "legal", ""]

    def sample(i, genre, group):
        return (group, str(i), "αβ" + chr(945+i), ["contract", "grave", "stone", "decree"][i % 4],
                dict(document_type=genre))

    train = [sample(i, genre, str(i)) for i, genre in enumerate(genres)]
    train.append(sample(7, "building", "2"))
    held = [sample(i+8, genre, str(i+8)) for i, genre in enumerate(genres[:4])]
    return train, held


class GenreTransferTests(unittest.TestCase):
    def test_random_control_keeps_groups_whole_and_matches_multiplicity(self):
        train, _ = fixture()
        for genre in transfer.GENRES:
            conditions = transfer._conditions(train, genre)
            available = conditions["genre_available"]
            excluded = conditions["genre_excluded"]
            random = conditions["size_matched_random"]
            self.assertEqual(random, transfer._matched(available, excluded))
            self.assertNotIn("", {r[4]["document_type"] for r in available})
            self.assertNotIn(genre, {r[4]["document_type"] for r in excluded})
            self.assertEqual(sorted(Counter(r[0] for r in random).values()), sorted(Counter(r[0] for r in excluded).values()))
            self.assertEqual([r for r in available if r[0] in {x[0] for x in random}], random)

    def test_genre_does_not_narrow_candidates_or_enter_text_fit(self):
        train, held = fixture()
        with TemporaryDirectory() as tmp, patch.object(transfer.context, "_scores", wraps=transfer.context._scores) as fit:
            rows = transfer._genre(train, held, "legal", "cpu", Path(tmp))
            details = [json.loads(x) for x in (Path(tmp) / "legal-queries.jsonl").read_text().splitlines()]
            self.assertEqual({r["candidates"] for r in details}, {4})
            self.assertEqual({r["n"] for r in rows}, {1})
            self.assertEqual(len({r["eval_sha256"] for r in rows}), 1)
            self.assertEqual(next(r["value"] for r in rows if r["method"] == "chance" and r["metric"] == "top1"), .25)
            self.assertEqual(fit.call_count, 3)
            for call in fit.call_args_list:
                self.assertIsNone(call.args[2])
                self.assertTrue(call.kwargs["text_only"])
                self.assertTrue(all(r[0] not in {q[0] for q in held} for r in call.args[0]))

    def test_no_observed_training_genre_cannot_claim_transfer_difference(self):
        train, held = fixture()
        rows = transfer._genre([r for r in train if r[4]["document_type"] != "legal"], held, "legal", "cpu", None)
        self.assertEqual(rows[0]["status"], "BLOCKED_DATA")
        self.assertIsNone(rows[0]["value"])

    def test_replay_labelled_and_missing_egyptian_genres_stay_blocked(self):
        replay = [dict(dataset="canopus-" + direction) for direction in ("DG", "GD")]
        data = {"rosetta": "a", "canopus": "b"}
        with patch.object(transfer.alignment, "run", return_value=replay) as control:
            with patch.object(transfer.context, "panels", return_value=({}, {})):
                rows = transfer.p39(data, "full", "cpu", None)
        control.assert_called_once_with("a", "b", "full", "cpu", None)
        self.assertEqual([r["dataset"] for r in rows[:2]], ["royal-replay-canopus-DG", "royal-replay-canopus-GD"])
        missing = [r for r in rows if r["dataset"].startswith("egyptian")]
        self.assertEqual(len(missing), 2)
        self.assertTrue(all(r["status"] == "BLOCKED_DATA" and r["n"] == 0 for r in missing))
