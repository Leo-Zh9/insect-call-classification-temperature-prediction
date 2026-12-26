"""The published test scores and a small check against an explicit recordist resample."""
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_test_read as audit  # noqa: E402


class TestFinalTestAudit(unittest.TestCase):
    def test_published_read(self):
        rows = audit.table(audit.HERE / "test_predictions.csv")
        score = json.loads((audit.HERE / "scores.json").read_text())
        audit.verify_rows(rows, audit.table(ROOT / "data/splits/scored/exp1_fold1.csv"),
                          audit.table(ROOT / "data/splits/exp1_fold1.csv"), audit.table(ROOT / "data/records.csv"))
        result = audit.check_scores(rows, score)
        self.assertEqual(result.errors, [])
        self.assertGreater(result.n, 0)

        score["all"]["temperature"]["TW23"]["recordist_mae"]["value"] += 0.1
        result = audit.check_scores(rows, score)
        self.assertEqual(len(result.errors), 1)
        self.assertIn("all/temperature/TW23/recordist_mae/value", result.errors[0])

    def test_duplicate_id(self):
        with self.assertRaisesRegex(ValueError, "repeats a recording"):
            audit.unique([{"recording_id": "A"}, {"recording_id": "A"}], "test")

    def test_weighted_draws_match_copied_rows(self):
        rows = []
        for rec in range(3):
            for sp in range(2):
                for day in range(3 + rec):
                    y = 10.0 + day + sp + rec
                    rows.append({"recordist": rec, "species": sp, "y": y, "B1": 15 + sp,
                                 "B2": y + (day - rec), "TW23": 0.8 * y + 2,
                                 "rank_true_species": (rec + sp + day) % 7})
        n_boot = 20
        t, nm = audit.estimates(rows, n_boot)
        rng = np.random.default_rng(0)
        draws = rng.integers(0, 3, size=(n_boot, 3))
        for i, draw in enumerate(np.vstack((np.arange(3), draws))):
            sample = [r | {"recordist": j} for j, rec in enumerate(draw) for r in rows if r["recordist"] == rec]
            by_species, by_recordist = defaultdict(list), defaultdict(list)
            for r in sample:
                by_species[r["species"]].append(abs(r["TW23"] - r["y"]))
                by_recordist[r["recordist"]].append(abs(r["TW23"] - r["y"]))
            self.assertAlmostEqual(t["TW23"]["recordist_mae"][i], np.mean([np.mean(v) for v in by_recordist.values()]))
            self.assertAlmostEqual(t["TW23"]["species_mae"][i], np.mean([np.mean(v) for v in by_species.values()]))
            self.assertAlmostEqual(t["TW23"]["pooled_mae"][i], np.mean([abs(r["TW23"] - r["y"]) for r in sample]))
            self.assertAlmostEqual(t["TW23"]["within_species_slope"][i], 0.8)
            self.assertAlmostEqual(nm["NZ4"]["top5"][i], np.mean([r["rank_true_species"] < 5 for r in sample]))


if __name__ == "__main__":
    unittest.main()
