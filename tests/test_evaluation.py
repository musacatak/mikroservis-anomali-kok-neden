import math

import numpy as np
import pytest

from anomrca.evaluation import (ac_at_k, avg_at_k, bootstrap_ci, detection_outcome,
                                mcnemar_exact, rank_of, wilcoxon_paired)


def test_rank_of():
    assert rank_of(["a", "b", "c"], "b") == 2
    assert math.isinf(rank_of(["a"], "z"))
    assert math.isinf(rank_of(None, "a"))
    assert math.isinf(rank_of([], "a"))


def test_ac_and_avg_at_k():
    ranks = [1, 2, 3, np.inf]
    assert ac_at_k(ranks, 1) == 0.25
    assert ac_at_k(ranks, 3) == 0.75
    assert avg_at_k(ranks, 3) == pytest.approx((0.25 + 0.5 + 0.75) / 3)
    assert math.isnan(ac_at_k([], 1))


@pytest.mark.parametrize("alarm,expected", [(None, "missed"), (90, "early"), (100, "on_time"),
                                            (160, "on_time"), (161, "late")])
def test_detection_outcome(alarm, expected):
    assert detection_outcome(alarm, 100, tolerance=60) == expected


def test_bootstrap_ci_contains_estimate():
    est, lo, hi = bootstrap_ci([0, 1] * 50, n_boot=500)
    assert est == 0.5 and lo < 0.5 < hi
    assert bootstrap_ci([1, 1, 1], n_boot=50) == (1.0, 1.0, 1.0)


def test_mcnemar():
    a = [True] * 20 + [False] * 5
    b = [False] * 20 + [False] * 5
    assert mcnemar_exact(a, b) < 0.001
    assert mcnemar_exact(a, a) == 1.0


def test_wilcoxon():
    x = np.arange(1, 21, dtype=float)
    assert wilcoxon_paired(x + 5, x) < 0.001
    assert wilcoxon_paired(x, x) == 1.0
    assert wilcoxon_paired([1, np.inf], [1, 2]) == 1.0
