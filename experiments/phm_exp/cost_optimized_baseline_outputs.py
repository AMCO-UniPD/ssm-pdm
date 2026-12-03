"""Fit one cost-optimized fixed age and save per-life PHM train/test predictions."""

# ruff: noqa: E402 -- local source paths must be configured before project imports.

import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(1, str(SRC / "ceruleo"))

import numpy as np

from cost_optimized_fixed_age import (
    DEFAULT_COST_RATIO,
    POLICY_NAME,
    CostOptimizedFixedAge,
    complete_life_age,
    parse_cost_ratio,
)
from exp_config import setup_exp
from phm_paths import results_root
from utils import get_current_time, get_raw_phm_data, save_element


def prediction_outputs(model, dataset, split):
    predictions, targets = model.predict_lifes(dataset)
    ages = [complete_life_age(target) for target in targets]
    if not ages:
        raise ValueError(f"No complete PHM lives in {split} split")
    return {
        "y_pred": predictions,
        "y_true": [np.asarray(target).reshape(-1) for target in targets],
        "failure_ages": ages,
        "policy": POLICY_NAME,
        "split": split,
        "maintenance_age": model.fitted_RUL,
        "cost_ratio": str(model.ratio),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument(
        "--cost_ratio",
        default=str(DEFAULT_COST_RATIO),
        help="c_UL/c_UB per PHM sample, as a decimal or fraction (default: %(default)s)",
    )
    options, remaining = parser.parse_known_args()
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    try:
        ratio = parse_cost_ratio(options.cost_ratio)
    except ValueError as error:
        parser.error(str(error))
    sys.argv[1:] = remaining
    config, _, _, _ = setup_exp()
    train, test = get_raw_phm_data(config)
    model = CostOptimizedFixedAge(ratio).fit(train)
    print(f"Fitted maintenance age: {model.fitted_RUL} samples (ratio {model.ratio})")

    root = results_root(Path(__file__).resolve().parent)
    output_dir = root / "baseline_outputs" / POLICY_NAME / config.failure_type
    timestamp = get_current_time()
    for split, dataset in (("train", train), ("test", test)):
        outputs = prediction_outputs(model, dataset, split)
        outputs.update(
            failure_type=config.failure_type,
            train_phm_tools=config.train_phm_tools,
            test_phm_tools=config.test_phm_tools,
        )
        destination = output_dir / split
        destination.mkdir(parents=True, exist_ok=True)
        filename = f"{timestamp}_{POLICY_NAME}_{split}"
        save_element(outputs, str(destination), filename=filename, no_time=True)
        print(f"{split}: {destination / (filename + '.pickle')}")


if __name__ == "__main__":
    main()
