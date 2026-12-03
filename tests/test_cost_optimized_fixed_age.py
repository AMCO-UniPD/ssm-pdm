"""Verify age selection, Ceruleo prediction compatibility, and fixed-age plotting."""

# ruff: noqa: E402 -- configure local source paths and noninteractive plotting first.

import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/ceruleo")]

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ceruleo.results.results import PredictionResult

from business_metrics_plot import FixedAgeReference, plot_business_metrics_compact
from cost_optimized_fixed_age import (
    CostOptimizedFixedAge,
    complete_life_age,
    fixed_age_metrics,
    select_maintenance_age,
)


class Targets(list):
    rul_column = "RUL"

    def __init__(self, *ages):
        super().__init__(pd.DataFrame({"RUL": np.arange(age, -1, -1)}) for age in ages)


class FixedAgeTest(unittest.TestCase):
    def test_exact_search_matches_exhaustive_search(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            lives = [int(age) for age in rng.integers(0, 100, size=6)]
            for ratio in (Fraction(0), Fraction(1, 120), Fraction(1, 5), Fraction(1)):

                def key(age):
                    cost = sum(
                        int(age >= life) + ratio * max(life - age, 0) for life in lives
                    )
                    return cost, age

                self.assertEqual(
                    select_maintenance_age(lives, ratio),
                    min(range(max(lives) + 1), key=key),
                )

    def test_paper_example_and_earliest_tie(self):
        self.assertEqual(select_maintenance_age([900, 1000, 1100], "1/200"), 999)
        self.assertEqual(select_maintenance_age([9, 10], "1"), 9)
        self.assertEqual(select_maintenance_age([9, 10], "0"), 0)
        self.assertEqual(fixed_age_metrics([8, 9, 12], 9), (2 / 3, 1))
        with self.assertRaises(ValueError):
            select_maintenance_age([10], "-1/120")
        with self.assertRaises(ValueError):
            complete_life_age([2, 1, 0, 0])

    def test_fit_does_not_change_when_predicting_held_out_lives(self):
        model = CostOptimizedFixedAge("1/120").fit(Targets(10, 12))
        self.assertEqual(model.fitted_RUL, 9)
        outputs, truth = model.predict_lifes(Targets(4, 9, 12))
        self.assertEqual(model.fitted_RUL, 9)
        np.testing.assert_array_equal(outputs[0], [9, 8, 7, 6, 5])
        self.assertEqual(outputs[1][-1], 0)
        np.testing.assert_array_equal(outputs[2][-4:], [0, 0, 0, 0])
        self.assertEqual([complete_life_age(target) for target in truth], [4, 9, 12])

    def test_plots_use_the_same_unshifted_policy_for_both_cost_axes(self):
        config = SimpleNamespace(
            max_windows=4, n_maintenance_windows=5, add_shade=False, log_scale=False
        )
        truth = np.arange(10, -1, -1)
        results = {"predictive": [PredictionResult("life", truth, truth + 1)]}
        reference = FixedAgeReference(1 / 120, 0.5, 6, 9)
        earlier = FixedAgeReference(1 / 100_000, 0, 120, 1)
        with tempfile.TemporaryDirectory() as output_dir:
            for cost_axis in ("ratio", "margin"):
                with patch("matplotlib.figure.Figure.savefig"):
                    fig = plot_business_metrics_compact(
                        config,
                        results,
                        output_dir,
                        "test",
                        fixed_age_references=[reference, earlier],
                        cost_axis=cost_axis,
                    )
                self.addCleanup(plt.close, fig)
                ub, ul, cost = (axis.lines[-2] for axis in fig.axes)
                early_ub, early_ul, early_cost = (axis.lines[-1] for axis in fig.axes)
                self.assertNotEqual(ub.get_color(), early_ub.get_color())
                np.testing.assert_allclose(early_ub.get_ydata(), 0)
                np.testing.assert_allclose(early_ul.get_ydata(), 120)
                np.testing.assert_allclose(ub.get_ydata(), 0.5)
                np.testing.assert_allclose(ul.get_ydata(), 6)
                if cost_axis == "ratio":
                    np.testing.assert_allclose(
                        cost.get_ydata(), 0.5 + 6 * cost.get_xdata()
                    )
                    np.testing.assert_allclose(
                        early_cost.get_ydata(), 120 * early_cost.get_xdata()
                    )
                else:
                    np.testing.assert_allclose(cost.get_ydata(), 0.55)
                    np.testing.assert_allclose(early_cost.get_ydata(), 1)
                    np.testing.assert_allclose(
                        fig.axes[2].lines[0].get_ydata(),
                        fig.axes[0].lines[0].get_ydata()
                        + reference.ratio * fig.axes[1].lines[0].get_ydata(),
                    )


if __name__ == "__main__":
    unittest.main()
