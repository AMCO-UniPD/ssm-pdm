#!/usr/bin/env python3
"""Build a Table IV-style Markdown report from completed PHM18 F3 runs."""

import argparse
from pathlib import Path
import sys

import numpy as np

from evaluate_phm_zero_shot import (
    F3_LIVES,
    MODELS,
    QUANTILES,
    read_json,
    record,
    unit_path,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
TABLE_ORDER = ("S5", "S4D", "S4", "MLP", "Linear", "LSTM", "RNN", "GRU", "Transformer")
FOLDS = (1, 2, 3, 4, 5)


def prediction_files(run_dir, model):
    """Use exactly the raw prediction artifacts pinned by the target run."""
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    if (
        manifest.get("phase"),
        manifest.get("status"),
        manifest.get("inputs", {}).get("model"),
    ) != ("target", "complete", model):
        raise ValueError(
            f"Expected a complete {model} F3 target run in {manifest_path}"
        )
    files = {}
    for result in manifest["results"].values():
        if tuple(life["Cycle ID"] for life in result["holdout"]) != F3_LIVES:
            raise ValueError(f"Unexpected F3 lives or life order in {manifest_path}")
        for unit, artifacts in result["units"].items():
            if unit in files:
                raise ValueError(f"Duplicate prediction unit {unit} in {manifest_path}")
            raw = artifacts["outputs"]
            path = Path(raw["path"])
            if path.resolve().parent != (run_dir / unit / "outputs").resolve():
                raise ValueError(
                    f"Raw prediction path does not match {run_dir / unit}: {path}"
                )
            if record(path)["sha256"] != raw["sha256"]:
                raise ValueError(f"Raw prediction file changed: {path}")
            files[unit] = path
    expected = {str(unit_path(fold, tau)) for fold in FOLDS for tau in QUANTILES}
    if files.keys() != expected:
        raise ValueError(
            f"{model} prediction units: missing {sorted(expected - files.keys())}; "
            f"extra {sorted(files.keys() - expected)}"
        )
    return files


def fold_scores(run_dir, model):
    from exp_config import ExperimentConfig
    from perf import lifes_metrics

    files = prediction_files(run_dir, model)
    config = ExperimentConfig(
        loss="window_quantile_reg",
        life_eval_loss="rmse",
        test_idx=list(range(len(F3_LIVES))),
    )
    config.add_params(dict(data_name="PHM", model_name=model, save_metrics_df=False))
    scores = np.empty((len(FOLDS), len(QUANTILES)))
    expected_lives = [f"Life_{i}" for i in config.test_idx]
    for i, fold in enumerate(FOLDS):
        for j, tau in enumerate(QUANTILES):
            path = files[str(unit_path(fold, tau))]
            metrics = lifes_metrics(
                config=config, outputs_file=str(path), tau=tau, compute_stats=False
            )
            life_rmse = metrics["Eval Loss"].to_numpy()
            if (
                list(metrics.index) != expected_lives
                or not np.isfinite(life_rmse).all()
            ):
                raise ValueError(
                    f"Expected one finite RMSE for each of the two lives in {path}"
                )
            scores[i, j] = life_rmse.mean()
    return scores


def render_markdown(scores_by_model):
    lines = [
        "# PHM18 F3 zero-shot RMSE",
        "",
        "F1-trained models evaluated on the two F3 holdout lives (`Cycle_1_3` and `Cycle_3_1`). "
        "Each cell reports mean ± sample standard deviation over five folds. Within each fold, "
        "the two per-life RMSEs are averaged with equal weight. The same two lives are used in each fold.",
        "",
        "| Model | " + " | ".join(f"τ = {tau}" for tau in QUANTILES) + " |",
        "|:---|" + "---:|" * len(QUANTILES),
    ]
    for model, scores in scores_by_model.items():
        if (
            scores.shape != (len(FOLDS), len(QUANTILES))
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"{model}: expected five finite fold scores per quantile")
        cells = [
            f"{mean:.2f} ± {sd:.2f}"
            for mean, sd in zip(
                scores.mean(axis=0), scores.std(axis=0, ddof=1), strict=True
            )
        ]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Parent of <model>-table-iv-f3 directories",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination .md file"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=TABLE_ORDER,
        help="Report a subset (default: all nine models)",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".md":
        parser.error("--output must be an .md file")
    models = list(dict.fromkeys(args.models))
    report = render_markdown(
        {
            model: fold_scores(
                args.results_root / f"{model.lower()}-table-iv-f3", model
            )
            for model in models
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
