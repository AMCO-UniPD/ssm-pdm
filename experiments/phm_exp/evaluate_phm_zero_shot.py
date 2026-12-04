#!/usr/bin/env python3
"""Replay original Table IV F1 predictions or save frozen PHM18 F3 predictions."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

F1_LIVES = ("Cycle_1_1", "Cycle_1_2", "Cycle_2_1", "Cycle_2_2", "Cycle_5_1")
F3_LIVES = ("Cycle_1_3", "Cycle_3_1")
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
SUFFIX = "_flow_low_windowed_quantile_weighted_cv_phm_in_features"
REVISIONS = {
    "9dfaf79": "9dfaf79d70b0fb247cf341ca118fd932216c9db4",
    "2ff28d7": "2ff28d7ac03b4737cfc37f5eeb8b1d3d48cb3220",
    "3b9cdf6": "3b9cdf644bf3732d2b01d7276556a3932c807cf8",
}
MODELS = (
    dict.fromkeys(("S4D", "S4", "S5", "MLP", "Linear"), "9dfaf79")
    | dict.fromkeys(("LSTM", "RNN", "GRU"), "2ff28d7")
    | {"Transformer": "3b9cdf6"}
)
# Filenames selected from W&B's evaluation log; for GRU also verified against
# the combined fold pickle used for reporting. Never select by file mtime.
CHECKPOINT_TIMES = {
    ("S5", 5, 0.25): "12-07-2026_10-08-58",
    ("RNN", 3, 0.75): "18-07-2026_08-41-24",
    ("RNN", 4, 0.75): "18-07-2026_16-00-21",
    ("GRU", 3, 0.1): "18-07-2026_08-41-47",
    ("Transformer", 1, 0.1): "20-07-2026_10-54-03",
}
GRU_OUTPUT_TIME = "18-07-2026_08-41-47"
ATOL, RTOL = 1e-3, 1e-5  # benchmark RUL units


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="S4D")
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument(
        "--history-root",
        type=Path,
        required=True,
        help="Contains detached checkouts named by short revision",
    )
    p.add_argument("--phase", required=True, choices=("replay", "target"))
    p.add_argument(
        "--replay-dir",
        type=Path,
        help="Passed replay output, required for --phase target",
    )
    p.add_argument(
        "--device", default="cuda", help="Use CUDA_VISIBLE_DEVICES to select a GPU"
    )
    return p.parse_args()


def record(path):
    path = path.resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    with path.open("rb") as stream:
        return {
            "path": str(path),
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }


def read_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def unit_path(fold, tau):
    return Path(f"fold_{fold}") / f"quantile_{tau}"


def one_pickle(directory):
    matches = sorted(
        p for p in directory.glob("*.pickle") if p.is_file() and p.stat().st_size
    )
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one nonempty pickle in {directory}; found {len(matches)}"
        )
    return matches[0]


def revision_for(model, fold, tau):
    if model == "Linear" and (fold > 2 or (fold == 2 and tau == 0.9)):
        return "2ff28d7"
    return MODELS[model]


def pin_artifacts(root, model):
    """Resolve every checkpoint and F1 reference before creating any outputs."""
    units = []
    for fold in range(1, 6):
        for tau in QUANTILES:
            unit = {
                "fold": fold,
                "tau": tau,
                "revision": revision_for(model, fold, tau),
            }
            directory_model = "RULTransformer" if model == "Transformer" else model
            for kind in ("best_models", "outputs", "combined_outputs"):
                experiment_model = model if kind == "outputs" else directory_model
                directory = (
                    root
                    / kind
                    / directory_model
                    / "flow_low/windowed_quantile_weighted"
                    / (experiment_model + SUFFIX)
                    / unit_path(fold, tau)
                )
                checkpoint_time = CHECKPOINT_TIMES.get((model, fold, tau))
                if kind == "best_models" and checkpoint_time:
                    path = (
                        directory
                        / f"{checkpoint_time}_{checkpoint_time}_best_model.pickle"
                    )
                elif (model, fold, tau) == ("GRU", 3, 0.1) and kind != "best_models":
                    path = (
                        directory
                        / f"{GRU_OUTPUT_TIME}_{GRU_OUTPUT_TIME}_{kind}_GRU.pickle"
                    )
                else:
                    path = one_pickle(directory)
                unit[kind] = record(path)
            units.append(unit)
    return units


def git(checkout, *args):
    return subprocess.check_output(
        ["git", "-C", str(checkout), *args], text=True
    ).strip()


def historical_checkout(history_root, revision):
    checkout = (history_root / revision).resolve(strict=True)
    if git(checkout, "rev-parse", "HEAD") != REVISIONS[revision]:
        raise ValueError(f"{checkout} is not at {REVISIONS[revision]}")
    if git(
        checkout,
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules=none",
    ):
        raise ValueError(f"Historical checkout contains tracked changes: {checkout}")
    ceruleo_rev = git(checkout, "rev-parse", "HEAD:src/ceruleo")
    if git(checkout / "src/ceruleo", "rev-parse", "HEAD") != ceruleo_rev:
        raise ValueError(f"Initialize the original CeRULeO submodule in {checkout}")
    config = checkout / "experiments/phm_exp/config"
    return {
        "root": str(checkout),
        "revision": REVISIONS[revision],
        "ceruleo": ceruleo_rev,
        "experiment_config": record(config / "ssm_exp_config.yaml"),
        "model_config": record(config / "ssm_config.yaml"),
    }


def compare_replay(actual, expected, lives):
    errors = {}
    for key in ("y_true", "y_pred"):
        if len(actual[key]) != len(lives) or len(expected[key]) != len(lives):
            raise ValueError(
                f"Replay {key}: expected {len(lives)} lives in both artifacts"
            )
    for i, life in enumerate(lives):
        true, old_true = (np.asarray(item["y_true"][i]) for item in (actual, expected))
        pred, old_pred = (np.asarray(item["y_pred"][i]) for item in (actual, expected))
        if not (
            true.shape == old_true.shape == pred.shape == old_pred.shape and true.size
        ):
            raise ValueError(f"{life}: target or prediction shape mismatch")
        if not np.isfinite(true).all() or not np.array_equal(true, old_true):
            raise ValueError(f"{life}: targets or padding/order differ")
        if not (np.isfinite(pred).all() and np.isfinite(old_pred).all()):
            raise ValueError(f"{life}: non-finite predictions")
        errors[life] = float(np.max(np.abs(pred - old_pred)))
        if not np.allclose(pred, old_pred, atol=ATOL, rtol=RTOL):
            raise ValueError(
                f"{life}: prediction mismatch (max absolute error {errors[life]:g})"
            )
    return errors


def check_target_payload(payload, lives):
    for life, y, p in zip(lives, payload["y_true"], payload["y_pred"], strict=True):
        y, p = np.asarray(y), np.asarray(p)
        if (
            y.shape != p.shape
            or not np.any(y > 0)
            or not np.isfinite(y).all()
            or not np.isfinite(p).all()
        ):
            raise ValueError(f"Invalid output for {life}")


def worker(job):
    """Use only historical modules for preprocessing, model construction and inference."""
    checkout = Path(job["checkout"]["root"])
    sys.path.insert(0, str(checkout / "src"))
    import torch
    import yaml
    from sklearn.model_selection import train_test_split
    import models
    import utils
    from config_vars import PHM_FAILURES, PHM_TOOLS
    from exp_config import ExperimentConfig, ModelConfig

    def config_from(key, cls):
        return cls.from_dict(
            yaml.safe_load(Path(job["checkout"][key]["path"]).read_text())
        )

    config = config_from("experiment_config", ExperimentConfig)
    model_config = config_from("model_config", ModelConfig)
    model_config.device = str(torch.device(job["device"]))
    config.add_params(
        dict(
            data_name="PHM",
            model_name=job["model"],
            failure_type="flow_low",
            save_outputs=True,
            save_combined_outputs=True,
            return_outputs=False,
            save_summary_dict=False,
            model_summary=False,
        )
    )
    dataset_root = Path(job["dataset_root"])
    output = Path(job["output"])
    is_replay = job["phase"] == "replay"
    frozen = output / f"transformer-{job['revision']}.pickle"

    def dataset(fault, train=False):
        return utils.PHMDataset2018(
            path=dataset_root.parent,
            failure_types=PHM_FAILURES[fault],
            tools=list(PHM_TOOLS) if train else None,
            train=train,
        )

    if is_replay:
        print(
            f"Fitting historical F1 evaluation transformer ({job['revision']})",
            flush=True,
        )
        source = dataset("flow_low", train=True)
        train, _ = train_test_split(source, test_size=config.val_size, random_state=42)
        transformer = utils.get_transformer(config, df=train)
        transformer.fit(train)
        with frozen.open("wb") as stream:
            pickle.dump(transformer, stream)
    else:
        frozen = Path(job["frozen"]["path"])
        transformer = read_pickle(frozen)

    lives = F1_LIVES if is_replay else F3_LIVES
    holdout = dataset("flow_low" if is_replay else "flow_leak")
    ids = list(holdout.cycles_metadata["Cycle ID"])
    if any(ids.count(life) != 1 for life in lives):
        raise ValueError(
            f"Requested holdout lives not uniquely present: {lives}; found {ids}"
        )
    positions = [ids.index(life) for life in lives]
    materialized = utils.TransData(holdout[positions].map(transformer))
    if any(
        not len(frame)
        or not np.any(frame["RUL"] > 0)
        or not np.isfinite(frame.to_numpy()).all()
        for frame in materialized.lives
    ):
        raise ValueError("A holdout life has unusable transformed features or RUL")
    loaders = utils.create_window_loaders(config, None, None, materialized, eval=True)
    if any(not len(loader) for loader in loaders["test_loaders"]):
        raise ValueError("A holdout life has no inference windows")
    loaders.update(test_lifes=materialized, test_idx=np.arange(len(lives)))
    details = holdout.cycles_metadata.iloc[positions][
        ["Cycle ID", "Tool", "Number of samples"]
    ]
    details = details.assign(
        transformed_samples=[len(frame) for frame in materialized.lives]
    )
    result = {
        "holdout": details.to_dict("records"),
        "units": {},
        "transformer": record(frozen),
    }

    # The historical loader used a separate fit on the F1 holdout only to
    # discover names. Provide names from the F1-training fit instead; the
    # historical PHM monotonic mask is constant and these models are nonmonotone.
    if config.monotonic:
        raise ValueError(
            "Historical evaluation here supports the nonmonotonic Table IV models only"
        )
    feature_names = list(transformer.columns())
    with patch.object(models, "get_phm_feature_names", return_value=feature_names):
        for unit in job["units"]:
            fold, tau = unit["fold"], unit["tau"]
            key = unit_path(fold, tau)
            print(f"{job['phase']} {job['model']} {key}", flush=True)
            with tempfile.TemporaryDirectory(prefix="phm-unit-", dir=output) as temp:
                work = Path(temp)
                checkpoint = work / "model"
                checkpoint.mkdir()
                path = Path(unit["best_models"]["path"])
                (checkpoint / path.name).symlink_to(path)
                destination = work if is_replay else output / key
                raw = destination / "outputs"
                combined = destination / "combined_outputs"
                raw.mkdir(parents=True)
                combined.mkdir()
                models.best_model_perf(
                    loaders,
                    config,
                    model_config,
                    device=model_config.device,
                    best_model_path=str(checkpoint),
                    outputs_path=str(raw),
                    combined_outputs_path=str(combined),
                    tau=tau,
                )
                result["units"][str(key)] = {}
                for kind, directory in (
                    ("outputs", raw),
                    ("combined_outputs", combined),
                ):
                    actual = one_pickle(directory)
                    try:
                        if is_replay:
                            result["units"][str(key)][kind] = compare_replay(
                                read_pickle(actual),
                                read_pickle(unit[kind]["path"]),
                                lives,
                            )
                        else:
                            check_target_payload(read_pickle(actual), lives)
                            result["units"][str(key)][kind] = record(actual)
                    except ValueError as exc:
                        raise ValueError(f"{key}/{kind}: {exc}") from exc
            dump_json(job["result"], result)


def require_replay(replay, inputs):
    if (replay.get("phase"), replay.get("status"), replay.get("inputs")) != (
        "replay",
        "complete",
        inputs,
    ):
        raise ValueError(
            "A complete F1 replay with identical input fingerprints is required"
        )
    for revision in inputs["checkouts"]:
        result = replay["results"][revision]
        expected = {
            str(unit_path(u["fold"], u["tau"]))
            for u in inputs["units"]
            if u["revision"] == revision
        }
        if set(result["units"]) != expected or any(
            set(unit) != {"outputs", "combined_outputs"}
            for unit in result["units"].values()
        ):
            raise ValueError(f"Incomplete F1 replay for {revision}")
        if record(Path(result["transformer"]["path"])) != result["transformer"]:
            raise ValueError(f"Frozen F1 transformer changed: {revision}")


def run(args):
    if bool(args.replay_dir) != (args.phase == "target"):
        raise ValueError("--replay-dir is required only for --phase target")
    source = args.dataset.resolve(strict=True)
    if source.name != "phm_data_challenge_2018":
        raise ValueError(
            "--dataset must point to the phm_data_challenge_2018 directory"
        )
    output = args.output.resolve()
    if any(
        output.is_relative_to(path.resolve())
        for path in (args.benchmark_root, source, args.history_root)
    ):
        raise ValueError(
            "Output must be outside the benchmark, dataset and historical checkout trees"
        )
    units = pin_artifacts(args.benchmark_root, args.model)
    checkouts = {
        rev: historical_checkout(args.history_root, rev)
        for rev in sorted({u["revision"] for u in units})
    }
    inputs = dict(
        model=args.model,
        units=units,
        checkouts=checkouts,
        device=args.device,
        runtime={
            "python": sys.version,
            **{
                package: version(package)
                for package in (
                    "torch",
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "pyarrow",
                )
            },
        },
        runner=record(Path(__file__)),
        dataset_root=str(source),
        train_manifest=record(source / "processed/train_cycles/cycles.csv"),
        test_manifest=record(source / "processed/test_cycles/cycles.csv"),
        tolerances={"atol": ATOL, "rtol": RTOL},
    )
    replay = None
    if args.replay_dir:
        replay = read_json(args.replay_dir / "manifest.json")
        require_replay(replay, inputs)
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    manifest = dict(status="running", phase=args.phase, inputs=inputs, results={})
    if replay:
        manifest["replay_manifest"] = record(args.replay_dir / "manifest.json")
    dump_json(manifest_path, manifest)
    try:
        for rev, checkout in checkouts.items():
            job = dict(
                model=args.model,
                checkout=checkout,
                revision=rev,
                phase=args.phase,
                device=args.device,
                dataset_root=str(source),
                output=str(output),
                result=str(output / f"results-{rev}.json"),
                units=[u for u in units if u["revision"] == rev],
            )
            if replay:
                job["frozen"] = replay["results"][rev]["transformer"]
            job_path = output / f"job-{rev}.json"
            dump_json(job_path, job)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--historical-worker",
                    str(job_path),
                ],
                cwd=checkout["root"],
                check=True,
            )
            manifest["results"][rev] = read_json(job["result"])
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        dump_json(manifest_path, manifest)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--historical-worker":
        worker(read_json(sys.argv[2]))
    else:
        run(parse_args())
