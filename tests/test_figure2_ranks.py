"""Check the figure comparison's direction, missing-data mask and tie convention."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce.figure2 import METRICS, ROSTER
from reproduce.figure2.audit import compare


class FigureRanksTest(unittest.TestCase):
    def test_hatches_ties_and_smaller_error(self):
        records = []
        for setting, methods in ROSTER.items():
            subsets = ["cmbs0", "cmbs1", "cmbs2"] if setting == "Norman" else [setting]
            for subset in subsets:
                for i, method in enumerate(methods):
                    records.append(
                        {
                            "scenario": subset,
                            "method": method,
                            **dict.fromkeys(METRICS, float(i)),
                        }
                    )
        scores = pd.DataFrame(records)
        single = scores.scenario.eq("H1 single")
        scores.loc[single & scores.method.eq("ContextMean"), "DE Spearman"] = 100
        scores.loc[single & scores.method.eq("STATE"), "DE Spearman"] = np.nan
        scores.loc[single & scores.method.eq("scGPT"), "DE Overlap@N"] = 7
        with tempfile.TemporaryDirectory() as tmp:
            detail, winners, mean = compare(scores, Path(tmp))
        self.assertEqual((len(detail), len(winners), len(mean)), (204, 30, 22))
        cells = detail.set_index(["scenario", "method", "metric"])
        hidden = cells.loc["H1 single", "ContextMean", "DE Spearman"]
        self.assertTrue(pd.isna(hidden.sample_rank))
        self.assertEqual(hidden.sample_rank_all, 1)
        self.assertFalse(hidden.complete_roster)
        self.assertEqual(
            cells.loc[("H1 single", "ContextMean", "wMSE"), "sample_minmax"], 1
        )
        tied = winners.set_index(["scenario", "metric"]).loc[
            "H1 single", "DE Overlap@N"
        ]
        self.assertEqual(tied.sample_winners, "PertVC, scGPT")
        self.assertFalse(tied.exact_match)
