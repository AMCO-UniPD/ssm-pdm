import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "zero_shot", ROOT / "experiments/phm_exp/evaluate_phm_zero_shot.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_replay_checks_shapes_targets_padding_and_finite_predictions():
    payload = {
        "y_pred": [np.array([2.0, 0.1, 0.2])],
        "y_true": [np.array([2.0, 0.0, 0.0])],
    }
    near = {**payload, "y_pred": [np.array([2.00001, 0.1, 0.2])]}
    assert runner.compare_replay(near, payload, ["Cycle_1_1"])["Cycle_1_1"] > 0
    for bad_pred, message in (
        ([2, 0.1], "shape mismatch"),
        ([2, 0.1, np.nan], "non-finite"),
        ([2, 0.1, 1], "prediction mismatch"),
    ):
        with pytest.raises(ValueError, match=message):
            runner.compare_replay(
                {**payload, "y_pred": [np.array(bad_pred)]}, payload, ["Cycle_1_1"]
            )
    with pytest.raises(ValueError, match="padding/order"):
        runner.compare_replay(
            {**payload, "y_true": [np.array([0, 2, 0])]}, payload, ["Cycle_1_1"]
        )


@pytest.mark.parametrize("model", runner.MODELS)
def test_artifact_layout_and_revision_coverage(tmp_path, model):
    folder = "RULTransformer" if model == "Transformer" else model
    for fold in range(1, 6):
        for tau in runner.QUANTILES:
            for kind in ("best_models", "outputs", "combined_outputs"):
                experiment = model if kind == "outputs" else folder
                path = (
                    tmp_path
                    / kind
                    / folder
                    / "flow_low/windowed_quantile_weighted"
                    / (experiment + runner.SUFFIX)
                    / runner.unit_path(fold, tau)
                )
                path.mkdir(parents=True)
                when = runner.CHECKPOINT_TIMES.get((model, fold, tau))
                if kind == "best_models" and when:
                    (path / "other.pickle").write_bytes(b"not selected")
                    name = f"{when}_{when}_best_model.pickle"
                elif (model, fold, tau) == ("GRU", 3, 0.1) and kind != "best_models":
                    when = runner.GRU_OUTPUT_TIME
                    name = f"{when}_{when}_{kind}_GRU.pickle"
                    (path / "other.pickle").write_bytes(b"not selected")
                else:
                    name = "only.pickle"
                (path / name).write_bytes(b"selected")
    units = runner.pin_artifacts(tmp_path, model)
    assert {(u["fold"], u["tau"]) for u in units} == {
        (f, q) for f in range(1, 6) for q in runner.QUANTILES
    }
    for unit in units:
        for kind in ("best_models", "outputs", "combined_outputs"):
            assert Path(unit[kind]["path"]).read_bytes() == b"selected"
    if model == "Linear":
        assert [u["revision"] for u in units] == ["9dfaf79"] * 9 + ["2ff28d7"] * 16


def test_ambiguous_checkpoint_is_rejected(tmp_path):
    (tmp_path / "a.pickle").write_bytes(b"first")
    (tmp_path / "b.pickle").write_bytes(b"second")
    with pytest.raises(ValueError, match="exactly one"):
        runner.one_pickle(tmp_path)


def test_target_requires_matching_complete_replay_and_transformer(tmp_path):
    transformer = tmp_path / "transformer.pickle"
    transformer.write_bytes(b"original")
    inputs = {
        "checkouts": {"revision": {}},
        "units": [{"revision": "revision", "fold": 1, "tau": 0.1}],
    }
    result = {
        "transformer": runner.record(transformer),
        "units": {"fold_1/quantile_0.1": {"outputs": {}, "combined_outputs": {}}},
    }
    replay = {
        "phase": "replay",
        "status": "complete",
        "inputs": inputs,
        "results": {"revision": result},
    }
    runner.require_replay(replay, inputs)
    with pytest.raises(ValueError, match="identical input fingerprints"):
        runner.require_replay(replay, {**inputs, "model": "different"})
    with pytest.raises(ValueError, match="complete F1 replay"):
        runner.require_replay({**replay, "status": "failed"}, inputs)
    transformer.write_bytes(b"different")
    with pytest.raises(ValueError, match="transformer changed"):
        runner.require_replay(replay, inputs)


def test_replay_then_target_reuses_frozen_pipeline(tmp_path, monkeypatch):
    dataset = tmp_path / "phm_data_challenge_2018"
    for split in ("train_cycles", "test_cycles"):
        manifest = dataset / "processed" / split / "cycles.csv"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("manifest fixture")
    units = [{"revision": "fake", "fold": 1, "tau": 0.1}]
    monkeypatch.setattr(runner, "pin_artifacts", lambda root, model: units)
    monkeypatch.setattr(
        runner, "historical_checkout", lambda root, rev: {"root": str(root)}
    )
    monkeypatch.setattr(runner, "version", lambda _: "runtime-fixture")
    jobs = []

    def run_worker(command, *, cwd, check):
        job = runner.read_json(command[-1])
        jobs.append(job)
        frozen = Path(job["output"]) / "transformer.pickle"
        if job["phase"] == "replay":
            frozen.write_bytes(b"fixture")
        else:
            assert job["frozen"] == jobs[0]["saved_transformer"]
            frozen = Path(job["frozen"]["path"])
        job["saved_transformer"] = runner.record(frozen)
        runner.dump_json(
            job["result"],
            {
                "transformer": job["saved_transformer"],
                "units": {
                    "fold_1/quantile_0.1": {"outputs": {}, "combined_outputs": {}}
                },
            },
        )

    monkeypatch.setattr(runner.subprocess, "run", run_worker)
    args = SimpleNamespace(
        model="S4D",
        benchmark_root=tmp_path / "benchmark",
        dataset=dataset,
        history_root=tmp_path / "history",
        output=tmp_path / "replay",
        phase="replay",
        replay_dir=None,
        device="cpu",
    )
    runner.run(args)
    assert [j["phase"] for j in jobs] == ["replay"]
    args.phase, args.replay_dir, args.output = (
        "target",
        args.output,
        tmp_path / "target",
    )
    runner.run(args)
    assert [j["phase"] for j in jobs] == ["replay", "target"]
    assert runner.read_json(args.output / "manifest.json")["status"] == "complete"


def test_target_payload_keeps_both_lives():
    payload = {"y_true": [[3, 1, 0], [2, 1, 0]], "y_pred": [[2, 1, 0], [3, 1, 0]]}
    runner.check_target_payload(payload, runner.F3_LIVES)
    with pytest.raises(ValueError):
        runner.check_target_payload({**payload, "y_pred": [[2, 1, 0]]}, runner.F3_LIVES)
