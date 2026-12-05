from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/phm_exp"))
import report_phm_f3_rmse as report  # noqa: E402
from evaluate_phm_zero_shot import dump_json, read_json  # noqa: E402


@pytest.fixture
def run_dir(tmp_path):
    units = {}
    for fold in report.FOLDS:
        for tau in report.QUANTILES:
            unit = report.unit_path(fold, tau)
            path = tmp_path / unit / "outputs" / "predictions.pickle"
            path.parent.mkdir(parents=True)
            # Different life lengths and huge padded errors distinguish a life
            # average from pooling samples, and verify the benchmark RMSE mask.
            targets = [np.array([10.0, 0.0]), np.array([10.0, 8.0, 0.0])]
            predictions = [
                np.array([10.0 + fold, 999.0]),
                np.array([12.0 + fold, 10.0 + fold, 999.0]),
            ]
            path.write_bytes(pickle.dumps({"y_true": targets, "y_pred": predictions}))
            units[str(unit)] = {"outputs": report.record(path)}
    dump_json(
        tmp_path / "manifest.json",
        {
            "phase": "target",
            "status": "complete",
            "inputs": {"model": "S4D"},
            "results": {
                "revision": {
                    "holdout": [{"Cycle ID": life} for life in report.F3_LIVES],
                    "units": units,
                }
            },
        },
    )
    return tmp_path


def test_rmse_averages_lives_before_fold_sd(run_dir):
    scores = report.fold_scores(run_dir, "S4D")
    np.testing.assert_array_equal(scores, np.tile(np.arange(2.0, 7.0)[:, None], (1, 5)))
    markdown = report.render_markdown({"S4D": scores})
    assert markdown.startswith("# PHM18 F3 zero-shot RMSE\n\n")
    assert "| S4D | " + "4.00 ± 1.58 | " * 4 + "4.00 ± 1.58 |" in markdown


def test_incomplete_or_changed_artifacts_are_rejected(run_dir):
    path = run_dir / "manifest.json"
    manifest = read_json(path)
    dump_json(path, {**manifest, "status": "running"})
    with pytest.raises(ValueError, match="complete S4D F3 target run"):
        report.prediction_files(run_dir, "S4D")
    dump_json(path, manifest)
    artifact = run_dir / report.unit_path(1, 0.1) / "outputs/predictions.pickle"
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Raw prediction file changed"):
        report.prediction_files(run_dir, "S4D")


def test_tail_rmse_scores_terminal_zero_but_not_padding(tmp_path):
    path = tmp_path / "combined.pickle"
    true = np.array([4.0, 4.0, 4.0, 2.0, 0.0, 0.0])
    # Index 4 is a real terminal zero; only index 5 is padding.
    pred = np.array([99.0, 99.0, 99.0, 2.0, 4.0, 999.0])
    path.write_bytes(pickle.dumps({"y_true": [true, true], "y_pred": [pred, pred]}))
    np.testing.assert_array_equal(
        report.tail_life_rmse(path, ([5, 5], 3), 2), [2.83, 2.83]
    )
    with pytest.raises(ValueError, match="Cannot score 6"):
        report.tail_life_rmse(path, ([5, 5], 3), 6)


def test_missing_fold_quantile_is_rejected(run_dir):
    path = run_dir / "manifest.json"
    manifest = read_json(path)
    del manifest["results"]["revision"]["units"]["fold_5/quantile_0.9"]
    dump_json(path, manifest)
    with pytest.raises(ValueError, match="missing.*fold_5/quantile_0.9"):
        report.prediction_files(run_dir, "S4D")
