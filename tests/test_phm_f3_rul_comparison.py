from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/phm_exp"))
from plot_f3_rul_comparison import chronological_order  # noqa: E402


def test_restores_historical_window_order_and_drops_padding():
    n, size = 143526, 5000
    indices = [(0, i) for i in range(0, n, size)]
    # The historical loader used a set difference for the flat windows, then
    # appended the failure window. Fake prediction values encode time order.
    flat = set(indices) - set(indices[-1:])
    saved_positions = [start for _, start in [*flat, indices[-1]]]
    predictions = np.concatenate(
        [np.arange(start, start + size) for start in saved_positions]
    )
    assert np.any(np.diff(predictions) != 1)
    target = np.concatenate(
        [
            np.full(n - 500, 500),
            np.arange(499, -1, -1),
            np.zeros(size * len(indices) - n),
        ]
    )
    order = chronological_order(target, n, size)
    np.testing.assert_array_equal(predictions[order], np.arange(n))
    assert target[order][-1] == 0  # terminal zero is not padding
    target[size - 1] = 499
    with pytest.raises(ValueError, match="flat prefix"):
        chronological_order(target, n, size)
