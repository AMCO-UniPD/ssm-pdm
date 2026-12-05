#!/usr/bin/env python3
"""Draw two compact business-metric figures from the saved PHM18 F3 predictions."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from evaluate_phm_zero_shot import read_pickle
from plot_f3_rul_comparison import comparison_inputs
from report_phm_f3_rmse import FOLDS


def prediction_results(paths, labels, order):
    from ceruleo.results.results import PredictionResult

    results = {}
    for label, path in paths.items():
        payload = read_pickle(path)
        # The RUL loader labels quantiles for its legend; the compact plotter
        # accepts model_quantile_value keys and formats the quantile labels itself.
        key = label.replace(" τ=", "_quantile_")
        results[key] = [
            PredictionResult(
                name=cycle, true_RUL=target[indices], predicted_RUL=pred[indices]
            )
            for (cycle, _), indices, target, pred in zip(
                labels, order, payload["y_true"], payload["y_pred"], strict=True
            )
        ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        required=True,
        type=Path,
        help="Parent of <model>-table-iv-f3 directories",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=FOLDS,
        default=1,
        help="Same fold for every curve (default: 1)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import utils  # noqa: F401  # Adds the checked-in CeRULeO to the import path.
    from business_metrics_plot import plot_business_metrics_compact

    # Match the PHM benchmark grid. Linear axes keep zero-risk and zero-unused-
    # lifetime curves visible. Use full unpadded lives, not the RUL figure crop.
    config = SimpleNamespace(
        max_windows=100, n_maintenance_windows=10, add_shade=False, log_scale=False
    )
    comparisons = {
        name: comparison_inputs(
            args.results_root, args.fold, s4d_quantiles=s4d_quantiles
        )
        for name, s4d_quantiles in (("models-q0.5", False), ("s4d-quantiles", True))
    }
    for name, (paths, labels, order) in comparisons.items():
        figure = plot_business_metrics_compact(
            config,
            prediction_results(paths, labels, order),
            args.output_dir,
            f"phm-f3-{name}-fold-{args.fold}",
        )
        plt.close(figure)


if __name__ == "__main__":
    main()
