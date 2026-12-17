"""Run from the repository root with python -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd

from app import server as api


class InferenceTest(unittest.TestCase):
    def test_dashboard_meta(self):
        info = api.meta()
        self.assertEqual(info["threshold"], 0.21)
        self.assertEqual(info["metrics"]["Recall"], 0.8449)
        self.assertEqual(info["metrics_at_050"]["Recall"], 0.5214)
        self.assertEqual(list(info["weights"].values()), [1, 1, 2])
        self.assertEqual(info["inputs"], 56)
        self.assertEqual(len(info["demo_presets"]), 5)

    def test_equivalence(self):
        frame = pd.read_csv(next((api.ROOT_DIR / "data").glob("*.csv")))
        frame = frame.drop(columns=["customerID", "Churn"])
        # Match the API default for missing totals, distinct from training imputation.
        totals = pd.to_numeric(frame.TotalCharges, errors="coerce")
        frame["TotalCharges"] = totals.fillna(frame.MonthlyCharges * frame.tenure.clip(lower=1))
        frame = pd.concat([frame, pd.DataFrame([p["data"] for p in api.DEMO])], ignore_index=True)
        expected = api.PIPE[:-1].transform(frame)
        rows = frame.to_dict("records")
        for row in rows:
            api._engineer(row)
        actual = np.vstack([api._encode(row) for row in rows])
        np.testing.assert_array_equal(actual, expected)
        scores = api.CLF.predict_proba(expected)[:, 1]
        fast = np.array([api._votes(x.tobytes())[0] for x in actual])
        np.testing.assert_allclose(fast, scores, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(fast >= api.BEST_THRESHOLD, scores >= api.BEST_THRESHOLD)
        np.testing.assert_array_equal(fast.round(4), scores.round(4))

    def test_unknown_and_boundaries(self):
        for months in [-1, 0, 12, 13, 24, 25, 48, 49, 60, 61, 1001]:
            row = api.CustomerInput(tenure=months, TotalCharges=0, Contract="unknown").model_dump()
            expected = api.PIPE[:-1].transform(pd.DataFrame([row]))
            api._engineer(row)
            np.testing.assert_array_equal(api._encode(row), expected)

    def test_presets(self):
        for preset in api.DEMO:
            customer = api.CustomerInput(**preset["data"])
            x = api.PIPE[:-1].transform(pd.DataFrame([customer.model_dump()]))
            first = api.predict(customer)
            second = api.predict(customer)
            self.assertIn("CACHE", second["stages"][3]["name"])
            self.assertEqual(first["top_drivers"], second["top_drivers"])
            for name, est in api.MEMBERS:
                self.assertEqual(first["model_votes"][name], round(float(est.predict_proba(x)[0, 1]), 4))
            self.assertEqual(first["churn_probability"], round(float(api.CLF.predict_proba(x)[0, 1]), 4))


if __name__ == "__main__":
    unittest.main()
