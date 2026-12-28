import unittest

from scoring import ROOT, read, score
import pandas as pd
from recurrent import sequence_scores


class DemoTests(unittest.TestCase):
    def test_sequence_models(self):
        refs = pd.concat([read("recurrent_reference"), read("cases").query("role == 'IMP01'")])
        targets = refs.set_index(["case_id", "run_id"]).p_risk
        seen = set()
        for (case, week), frame in read("weekly").groupby(["case_id", "horizon"]):
            for run, (value, threshold) in sequence_scores(frame).items():
                expected = targets.loc[case, run]
                self.assertAlmostEqual(value, expected, delta=1e-6)
                self.assertEqual(value >= threshold, expected >= threshold)
                seen.add((case, run))
        self.assertEqual(len(seen), 72)

    def test_saved_probabilities(self):
        cases = read("cases").query("role == 'LR_B'")
        self.assertEqual(len(cases), 24)
        weekly = read("weekly").set_index(["case_id", "horizon"]).sort_index()
        for row in cases.itertuples():
            p, _ = score(weekly.loc[(row.case_id, row.horizon)])
            self.assertAlmostEqual(p, row.p_risk, delta=1e-8)
            self.assertEqual(p >= row.locked_threshold, row.predicted_label)

    def test_evaluation(self):
        runs = pd.read_csv(ROOT / "confusion.csv")
        metrics = read("metrics").set_index("run_id")
        self.assertEqual(len(runs), 44)
        for row in runs.itertuples():
            self.assertEqual(row.TN + row.TP + row.FP + row.FN, metrics.loc[row.run_id, "n"])
            budgets = read("alert_budget").query("run_id == @row.run_id")
            self.assertEqual(sorted(budgets.percent), [10, 20])
            self.assertTrue((budgets.tp + budgets.fp == budgets.k).all())

