from itertools import combinations

import numpy as np
import pytest

from backend.evaluation.peak_metrics import evaluate_r_peaks, match_r_peaks
from backend.exceptions import SignalError


@pytest.mark.parametrize("method", ["lab", "optimal"])
@pytest.mark.parametrize("fs,tol", [(250,12),(300,15),(360,18),(500,25)])
def test_tolerance(method, fs, tol):
    result = evaluate_r_peaks([100-tol, 300+tol, 500+tol+1, 800],
                              [100, 300, 500], fs, method=method)
    assert (result.tp, result.fp, result.fn) == (2, 2, 1)
    assert result.sensitivity == pytest.approx(200/3)
    assert result.ppv == 50 and result.f1 == pytest.approx(400/7)
    assert result.mae_samples == tol
    np.testing.assert_array_equal(result.matching.false_positives, [501+tol,800])
    np.testing.assert_array_equal(result.matching.false_negatives, [500])


@pytest.mark.parametrize("method", ["lab", "optimal"])
def test_missing_and_empty(method):
    assert evaluate_r_peaks([1], None, 360, method=method) is None
    a = evaluate_r_peaks([], [], 360, method=method)
    assert a.f1 is a.sensitivity is a.ppv is a.mae_ms is None
    assert a.matching.pairs.shape == (0, 2)
    b = evaluate_r_peaks([], [2], 360, method=method)
    assert b.fn == 1 and b.sensitivity == b.f1 == 0 and b.ppv is None
    c = evaluate_r_peaks([1], [], 360, method=method)
    assert c.fp == 1 and c.ppv == c.f1 == 0 and c.sensitivity is None
    assert evaluate_r_peaks([10], [10], 360, 0, method).f1 == 100


def test_conflicting_pairs():
    assert evaluate_r_peaks([90, 103], [100, 120], 360).tp == 1
    assert evaluate_r_peaks([90, 103], [100, 120], 360, method="optimal").tp == 2
    a = evaluate_r_peaks([90, 101], [100], 360, method="optimal")
    assert (a.tp, a.fp, a.mae_samples) == (1, 1, 1)


def test_optimal_against_exhaustive():
    rng = np.random.default_rng(2026)
    for _ in range(100):
        d, r = [sorted(rng.choice(30, 5, replace=False)) for _ in range(2)]
        scores = [(0,0)]
        for size in range(1, 6):
            for p in combinations(d, size):
                for q in combinations(r, size):
                    errors = [abs(i-j) for i,j in zip(p,q)]
                    if max(errors) <= 4:
                        scores.append((size, -sum(errors)))
        a = match_r_peaks(d, r, 1000, 4, "optimal")
        assert (len(a.pairs), -np.abs(a.pairs[:,0]-a.pairs[:,1]).sum()) == max(scores)


@pytest.mark.parametrize("peaks", [[1,1], [5,3], [1.5], [-1], [100], [np.inf]])
def test_invalid_indices(peaks):
    with pytest.raises(SignalError):
        match_r_peaks(peaks, [], 360, n_samples=100)


@pytest.mark.parametrize("tol", [-1, np.inf, np.nan, "50"])
def test_invalid_tolerance(tol):
    with pytest.raises(SignalError):
        match_r_peaks([], [], 360, tol)
