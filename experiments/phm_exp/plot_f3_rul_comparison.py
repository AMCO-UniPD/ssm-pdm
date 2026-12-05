#!/usr/bin/env python3
"""Compare median RUL across models or all five S4D quantiles on the F3 lives."""

import argparse
from pathlib import Path
import sys

import numpy as np

from evaluate_phm_zero_shot import (
    F3_LIVES,
    QUANTILES,
    read_json,
    read_pickle,
    record,
    unit_path,
)
from phm_f3_windows import chronological_order, historical_window_size
from report_phm_f3_rmse import FOLDS, TABLE_ORDER

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
TAU = 0.5


def comparison_inputs(results_root, fold, *, s4d_quantiles=False):
    paths = {}
    reference = None
    selections = (
        [(f"S4D τ={tau:g}", "S4D", tau) for tau in QUANTILES]
        if s4d_quantiles
        else [(model, model, TAU) for model in TABLE_ORDER]
    )
    for label, model, tau in selections:
        key = unit_path(fold, tau)
        run = results_root / f"{model.lower()}-table-iv-f3"
        manifest = read_json(run / "manifest.json")
        if (
            manifest.get("phase"),
            manifest.get("status"),
            manifest.get("inputs", {}).get("model"),
        ) != ("target", "complete", model):
            raise ValueError(f"Expected a complete {model} F3 target run in {run}")
        matching = [
            (rev, result)
            for rev, result in manifest["results"].items()
            if str(key) in result["units"]
        ]
        if len(matching) != 1:
            raise ValueError(
                f"Expected one {model} prediction unit for {key}, found {len(matching)}"
            )
        revision, result = matching[0]
        config_file = manifest["inputs"]["checkouts"][revision]["experiment_config"]
        window_size = historical_window_size(config_file)
        labels = [(life["Cycle ID"], life["Tool"]) for life in result["holdout"]]
        lengths = [life["transformed_samples"] for life in result["holdout"]]
        layout = (lengths, window_size)
        if tuple(cycle for cycle, _ in labels) != F3_LIVES:
            raise ValueError(f"Unexpected life order for {model}: {labels}")
        raw = result["units"][str(key)]["combined_outputs"]
        path = Path(raw["path"])
        if (
            path.resolve().parent != (run / key / "combined_outputs").resolve()
            or record(path)["sha256"] != raw["sha256"]
        ):
            raise ValueError(f"Combined prediction path or checksum mismatch: {path}")
        payload = read_pickle(path)
        targets = tuple(np.asarray(y) for y in payload["y_true"])
        predictions = tuple(np.asarray(y) for y in payload["y_pred"])
        if (
            len(targets) != 2
            or len(predictions) != 2
            or any(
                y.ndim != 1
                or y.shape != p.shape
                or not np.any(y != 0)
                or not np.isfinite(y).all()
                or not np.isfinite(p).all()
                for y, p in zip(targets, predictions)
            )
        ):
            raise ValueError(f"Invalid combined predictions: {path}")
        if reference is None:
            reference = targets, labels, layout
        elif (
            labels != reference[1]
            or layout != reference[2]
            or not all(
                np.array_equal(a, b) for a, b in zip(targets, reference[0], strict=True)
            )
        ):
            raise ValueError(
                f"True RUL, life labels, or window layout differ for {label}: {path}"
            )
        paths[label] = path
    targets, labels, (lengths, window_size) = reference
    order = [
        chronological_order(y, length, window_size)
        for y, length in zip(targets, lengths, strict=True)
    ]
    return paths, labels, order


def plot_comparison(paths, labels, order, output, *, n_last_samples=1000):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, MaxNLocator
    from exp_config import ExperimentConfig
    from plots import multi_plot_predictions_grid

    config = ExperimentConfig(
        nrows=1,
        ncols=2,
        test_idx=np.arange(len(labels)),
        plot_life_idx=list(range(len(labels))),
        full_life=True,
        save_plot=False,
    )
    config.data_name = "PHM"
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig = multi_plot_predictions_grid(
            config,
            paths,
            figsize=(7.1, 3.0),
            sample_order=order,
            n_last_samples=n_last_samples,
        )
        try:
            for ax, (cycle, tool) in zip(fig.axes, labels, strict=True):
                ax.set_title(f"{cycle} ({tool})")
                ax.set_xlabel(
                    f"Evaluation sample (last {n_last_samples:,})"
                    if n_last_samples
                    else "Evaluation sample"
                )
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.xaxis.set_major_formatter(EngFormatter(sep=""))
                ax.get_legend().remove()
                true = ax.lines[0]
                true.set(color="black", linewidth=1.1, zorder=4)
                for i, line in enumerate(ax.lines[1:]):
                    line.set(linewidth=0.85, linestyle=("-", "--", "-.")[i % 3])
            handles, names = fig.axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                names,
                ncol=(len(names) + 1) // 2,
                frameon=False,
                loc="upper center",
            )
            fig.tight_layout(rect=(0, 0, 1, 0.84))
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Parent of <model>-table-iv-f3 directories",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=FOLDS,
        default=1,
        help="Same fold for every model (default: 1)",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination .pdf or .png"
    )
    parser.add_argument(
        "--s4d-quantiles",
        action="store_true",
        help="Compare all five S4D quantiles instead of model medians",
    )
    parser.add_argument(
        "--last-samples",
        type=int,
        default=1000,
        help="Samples to show at the end of each life; use 0 for the full life",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() not in {".pdf", ".png"}:
        parser.error("--output must be a .pdf or .png file")
    if args.last_samples < 0:
        parser.error("--last-samples must be nonnegative")
    paths, labels, order = comparison_inputs(
        args.results_root, args.fold, s4d_quantiles=args.s4d_quantiles
    )
    plot_comparison(paths, labels, order, args.output, n_last_samples=args.last_samples)
    series = "S4D, all quantiles" if args.s4d_quantiles else f"all models, τ={TAU}"
    print(f"Wrote {args.output} (fold {args.fold}, {series})")


if __name__ == "__main__":
    main()
