import unittest

from scoring import ROOT, read, score
import pandas as pd


class DemoTests(unittest.TestCase):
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

