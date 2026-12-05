"""Recover the unpadded chronological samples of the historical F3 outputs."""

from pathlib import Path

import numpy as np
import yaml

from evaluate_phm_zero_shot import record


def historical_window_size(config_file):
    path = Path(config_file["path"])
    if record(path) != config_file:
        raise ValueError(f"Historical experiment config changed: {path}")
    config = yaml.safe_load(path.read_text())
    size = config["sequence_length"]
    if (
        size <= 0
        or config["stride"] != size
        or config["n_const_win"] != 0
        or config.get("ad", False)
    ):
        raise ValueError(f"Unsupported historical window policy: {path}")
    return size


def chronological_order(target, length, window_size):
    """Undo the historical set ordering for these F3 lives' flat-prefix windows."""
    starts = [(0, start) for start in range(0, length, window_size)]
    windows = target.reshape(-1, window_size)
    if (
        not starts
        or len(windows) != len(starts)
        or not np.all(windows[:-1] == windows[0, 0])
    ):
        raise ValueError("Expected a flat prefix followed by one F3 failure window")
    tail = length - starts[-1][1]
    if np.ptp(windows[-1, :tail]) == 0 or np.any(windows[-1, tail:] != 0):
        raise ValueError("Unexpected failure-window targets or padding")
    # Match the original select_windows() expression, then invert its order.
    saved = list(set(starts) - set(starts[-1:])) + starts[-1:]
    order = (
        np.argsort([start for _, start in saved])[:, None] * window_size
        + np.arange(window_size)
    ).reshape(-1)[:length]
    if np.any(np.diff(target[order]) > 0):
        raise ValueError("Restored RUL is not nonincreasing")
    return order
