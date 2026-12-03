"""A Ceruleo fixed-age baseline fitted on complete PHM run-to-failure lives."""

from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate

import numpy as np
from ceruleo.dataset.utils import iterate_over_target
from ceruleo.models.baseline import BaselineModel


POLICY_NAME = "cost_optimized_fixed_age"
DEFAULT_COST_RATIO = Fraction(1, 120)


def parse_cost_ratio(ratio):
    """Accept a decimal or fraction; use exact arithmetic to resolve ties."""
    try:
        ratio = Fraction(str(ratio))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(
            "Cost ratio must be a nonnegative decimal or fraction"
        ) from error
    if ratio < 0:
        raise ValueError("Cost ratio must be nonnegative")
    return ratio


def complete_life_age(target):
    """Get the failure age from PHM's unpadded, row-count RUL target."""
    target = np.asarray(target).reshape(-1)
    if not np.array_equal(target, np.arange(len(target) - 1, -1, -1)) or not len(
        target
    ):
        raise ValueError("Expected a complete PHM life with RUL counting down to zero")
    return len(target) - 1


def select_maintenance_age(failure_ages, ratio):
    """Minimize empirical cost over nonnegative whole sample ages, earliest on ties."""
    ratio = parse_cost_ratio(ratio)
    ages = sorted(failure_ages)
    if not ages or any(age < 0 or int(age) != age for age in ages):
        raise ValueError("Provide at least one nonnegative whole failure age")
    ages = [int(age) for age in ages]
    if ratio == 0:
        return 0

    prefix_sums = list(accumulate(ages, initial=0))

    def cost_key(age):
        breaks = bisect_right(ages, age)  # Failure at the scheduled age counts.
        unused = prefix_sums[-1] - prefix_sums[breaks] - age * (len(ages) - breaks)
        return (ratio.denominator * breaks + ratio.numerator * unused, age)

    # Between failures the cost decreases until the last feasible sample before
    # the next failure. At and beyond the last failure all ages have cost 1.
    candidates = {0, ages[-1], *(age - 1 for age in ages if age > 0)}
    return min(candidates, key=cost_key)


def fixed_age_metrics(failure_ages, maintenance_age):
    """Score the actual schedule, independent of any margin or RUL extrapolation."""
    remaining = np.asarray(failure_ages) - maintenance_age
    if not remaining.size:
        raise ValueError("At least one life is required to score the fixed age")
    return float(np.mean(remaining <= 0)), float(np.maximum(remaining, 0).mean())


class CostOptimizedFixedAge(BaselineModel):
    """Reuse Ceruleo's per-life RUL prediction with a cost-selected fitted age."""

    def __init__(self, ratio=DEFAULT_COST_RATIO):
        super().__init__(mode=POLICY_NAME)
        self.ratio = parse_cost_ratio(ratio)

    def fit(self, dataset):
        self.fitted_RUL = select_maintenance_age(
            (complete_life_age(target) for target in iterate_over_target(dataset)),
            self.ratio,
        )
        return self
