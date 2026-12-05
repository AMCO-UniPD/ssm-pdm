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
    read_pickle,
    record,
    unit_path,
)
from phm_f3_windows import chronological_order, historical_window_size

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
TABLE_ORDER = ("S5", "S4D", "S4", "MLP", "Linear", "LSTM", "RNN", "GRU", "Transformer")
FOLDS = (1, 2, 3, 4, 5)


def prediction_files(run_dir, model, *, tail=False):
    """Resolve manifest-pinned files, with window layout for a tail report."""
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
    kind = "combined_outputs" if tail else "outputs"
    for revision, result in manifest["results"].items():
        if tuple(life["Cycle ID"] for life in result["holdout"]) != F3_LIVES:
            raise ValueError(f"Unexpected F3 lives or life order in {manifest_path}")
        layout = None
        if tail:
            config = manifest["inputs"]["checkouts"][revision]["experiment_config"]
            layout = (
                [life["transformed_samples"] for life in result["holdout"]],
                historical_window_size(config),
            )
        for unit, artifacts in result["units"].items():
            if unit in files:
                raise ValueError(f"Duplicate prediction unit {unit} in {manifest_path}")
            artifact = artifacts[kind]
            path = Path(artifact["path"])
            if path.resolve().parent != (run_dir / unit / kind).resolve():
                raise ValueError(
                    f"{kind} prediction path does not match {run_dir / unit}: {path}"
                )
            if record(path)["sha256"] != artifact["sha256"]:
                prefix = "Combined" if tail else "Raw"
                raise ValueError(f"{prefix} prediction file changed: {path}")
            files[unit] = path, layout
    expected = {str(unit_path(fold, tau)) for fold in FOLDS for tau in QUANTILES}
    if files.keys() != expected:
        raise ValueError(
            f"{model} prediction units: missing {sorted(expected - files.keys())}; "
            f"extra {sorted(files.keys() - expected)}"
        )
    return files


def tail_life_rmse(path, layout, last_samples):
    import torch
    from loss import SSMRMSELoss

    lengths, window_size = layout
    payload = read_pickle(path)
    rmse = SSMRMSELoss()
    scores = []
    for length, true, pred in zip(
        lengths, payload["y_true"], payload["y_pred"], strict=True
    ):
        true, pred = np.asarray(true), np.asarray(pred)
        if true.ndim != 1 or pred.shape != true.shape or length < last_samples:
            raise ValueError(
                f"Cannot score {last_samples} chronological samples in {path}"
            )
        order = chronological_order(true, length, window_size)[-last_samples:]
        # Padding is already gone; a real terminal zero is a valid observation.
        loss = rmse(
            torch.from_numpy(pred[order]),
            torch.from_numpy(true[order]),
            torch.ones(last_samples, dtype=torch.bool),
        )
        scores.append(round(loss.item(), 2))
    return np.asarray(scores)


def fold_scores(run_dir, model, *, last_samples=0):
    from exp_config import ExperimentConfig
    from perf import lifes_metrics

    files = prediction_files(run_dir, model, tail=bool(last_samples))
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
            path, layout = files[str(unit_path(fold, tau))]
            if last_samples:
                life_rmse = tail_life_rmse(path, layout, last_samples)
            else:
                metrics = lifes_metrics(
                    config=config, outputs_file=str(path), tau=tau, compute_stats=False
                )
                life_rmse = metrics.reindex(expected_lives)["Eval Loss"].to_numpy()
                if list(metrics.index) != expected_lives:
                    raise ValueError(f"Unexpected life metric indices in {path}")
            if len(life_rmse) != len(F3_LIVES) or not np.isfinite(life_rmse).all():
                raise ValueError(
                    f"Expected one finite RMSE for each of the two lives in {path}"
                )
            scores[i, j] = life_rmse.mean()
    return scores


def render_markdown(scores_by_model, *, last_samples=0):
    title = "# PHM18 F3 zero-shot RMSE"
    if last_samples:
        title += f" — last {last_samples:,} samples"
    lines = [
        title,
        "",
        "F1-trained models evaluated on the two F3 holdout lives (`Cycle_1_3` and `Cycle_3_1`). "
        "Each cell reports mean ± sample standard deviation over five folds. Within each fold, "
        "the two per-life RMSEs are averaged with equal weight. The same two lives are used in each fold.",
        "",
        "| Model | " + " | ".join(f"τ = {tau}" for tau in QUANTILES) + " |",
        "|:---|" + "---:|" * len(QUANTILES),
    ]
    if last_samples:
        lines[3:3] = [
            "",
            f"RMSE uses the final {last_samples:,} chronological, unpadded evaluation samples of each life, matching the corresponding plot crop.",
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
    parser.add_argument(
        "--last-samples",
        type=int,
        default=0,
        help="Score this many unpadded samples at the end of each life (default: full life)",
    )
    args = parser.parse_args()
    if args.last_samples < 0:
        parser.error("--last-samples must be nonnegative")
    if args.output.suffix.lower() != ".md":
        parser.error("--output must be an .md file")
    models = list(dict.fromkeys(args.models))
    report = render_markdown(
        {
            model: fold_scores(
                args.results_root / f"{model.lower()}-table-iv-f3",
                model,
                last_samples=args.last_samples,
            )
            for model in models
        },
        last_samples=args.last_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
