# -*- coding: utf-8 -*-
import pytest
from lifelines.fitters.npmle import npmle, is_subset, create_turnbull_intervals, interval, reconstruct_survival_function
from numpy import testing as npt
from lifelines.datasets import load_mice
from lifelines import KaplanMeierFitter
import numpy as np
import pandas as pd


def test_is_subset():
    assert is_subset(interval(4, 4), interval(3, 7))
    assert is_subset(interval(4, 4), interval(4, 7))
    assert is_subset(interval(4, 7), interval(4, 7))
    assert is_subset(interval(4, 7), interval(3.9, 7))
    assert is_subset(interval(4, np.inf), interval(3, np.inf))

    assert not is_subset(interval(4, 9), interval(3.9, 7))
    assert not is_subset(interval(2, 9), interval(3.9, 7))
    assert not is_subset(interval(4, 9), interval(5, 7))


def test_create_turnbull_intervals():
    left, right = zip(*([0, 1], [4, 6], [2, 6], [0, 3], [2, 4], [5, 7]))
    assert create_turnbull_intervals(left, right) == [interval(0, 1), interval(2, 3), interval(4, 4), interval(5, 6)]

    left, right = zip(*[(0, 1)])
    assert create_turnbull_intervals(left, right) == [interval(0, 1)]

    left, right = zip(*[(-1, 1)])
    assert create_turnbull_intervals(left, right) == [interval(-1, 1)]

    left, right = zip(*[(-1, 1), (-2, 2)])
    assert create_turnbull_intervals(left, right) == [interval(-1, 1)]


def test_npmle():
    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    npt.assert_allclose(npmle(left, right, verbose=True)[0], np.array([0.16667016, 0.33332984, 0.125, 0.375]), rtol=1e-4)


@pytest.mark.parametrize("method", ["em", "scipy"])
def test_rescaling_weights_preserves_interval_fit(method):
    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    reference, _ = npmle(left, right, fit_method=method)
    for scale in (1e-9, 2, 1e308):
        p, _ = npmle(left, right, weights=np.full(len(left), scale), fit_method=method, max_iter=200)
        npt.assert_allclose(p, reference)


@pytest.mark.parametrize("method", ["em", "scipy"])
def test_zero_weight_observations_do_not_create_support(method):
    fit = KaplanMeierFitter().fit_interval_censoring([1, 2], [1, 2], weights=[1, 0], fit_method=method, max_iter=100)
    npt.assert_array_equal(fit.survival_function_.values, [[1, 1], [0, 0]])

    # An exact time with zero weight must not narrow a positive-weight interval.
    p, support = npmle([1, 2], [3, 2], weights=[1, 0], fit_method=method)
    assert support == [interval(1, 3)]
    npt.assert_array_equal(p, [1.0])


@pytest.mark.parametrize("weights", [[0, 0], [-1, 2], [1, np.nan], [np.inf, 1], [1]])
def test_invalid_interval_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        npmle([1, 2], [1, 2], weights=weights, max_iter=5)


@pytest.mark.parametrize("method", ["em", "scipy"])
def test_boundary_optimum_with_positive_weights(method):
    # By symmetry p1 = p3 = x. The likelihood x**4 * (1-x)**2 is maximized at x = 1/2 on [0, 1/2].
    p, _ = npmle([1, 1, 2, 3], [1, 2, 3, 3], weights=[2, 1, 1, 2], fit_method=method, tol=1e-10)
    npt.assert_allclose(p, [0.5, 0, 0.5], atol=1e-5)


@pytest.mark.parametrize("method", ["em", "scipy"])
def test_disjoint_intervals_have_their_observed_frequencies(method):
    p, support = npmle([4, 1, 1], [5, 2, 2], weights=[1e-17, 1, 2], fit_method=method)
    assert support == [interval(1, 2), interval(4, 5)]
    npt.assert_allclose(p, [1.0, 1e-17 / 3], atol=0)


def test_unknown_interval_fit_method_raises():
    with pytest.raises(ValueError, match="fit_method"):
        npmle([1], [1], fit_method="unknown")


@pytest.mark.parametrize("method", ["em", "scipy"])
def test_npmle_with_weights(method):
    sol = np.array([0.2051282, 0.4102564, 0.0961539, 0.2884615])

    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    weights = np.array([2, 2, 2, 1, 1, 1, 1, 1, 1, 1])
    for scale in (1, 1e-9):
        p, _ = npmle(left, right, weights=scale * weights, fit_method=method)
        npt.assert_allclose(p, sol, rtol=1e-4)

    left, right = [1, 1, 8, 8, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 7, 8, 8, 10, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    npt.assert_allclose(npmle(left, right, fit_method=method)[0], sol, rtol=1e-4)


def test_sf_doesnt_return_nans():
    left = [6, 7, 8, 7, 5]
    right = [7, 8, 10, 16, 20]
    results = npmle(left, right)
    npt.assert_allclose(results[1], [interval(7, 7), interval(8, 8)])
    npt.assert_allclose(results[0], [0.5, 0.5])
    sf = reconstruct_survival_function(*results, timeline=[6, 7, 8, 16, 20])
    assert not np.isnan(sf.values).any()


def test_mice_and_optimization_flag():
    df = load_mice()
    results = npmle(df["l"], df["u"], verbose=True, optimize=True)
    npt.assert_allclose(results[0][0], 1 - 0.8571429, rtol=1e-4)
    npt.assert_allclose(results[0][-1], 0.166667, rtol=1e-4)


def test_mice_scipy():
    df = load_mice()
    results = npmle(df["l"], df["u"], verbose=True, fit_method="scipy")
    npt.assert_allclose(results[0][0], 1 - 0.8571429, rtol=1e-4)
    npt.assert_allclose(results[0][-1], 0.166667, rtol=1e-4)


def test_max_lower_bound_less_than_min_upper_bound():
    # https://github.com/CamDavidsonPilon/lifelines/issues/1151
    import numpy as np
    import pandas as pd
    from lifelines import KaplanMeierFitter

    # Data
    np.random.seed(1)
    left0 = np.random.normal(loc=60, scale=2, size=20)
    add_time = np.random.normal(loc=100, scale=2, size=10)
    right1 = left0[0:10] + add_time
    right0 = right1.tolist() + [np.inf] * 10

    # KaplanMeier
    model = KaplanMeierFitter()
    model.fit_interval_censoring(lower_bound=left0, upper_bound=right0)


def test_em_line_search_preserves_simplex_normalization():
    from lifelines.exceptions import ConvergenceWarning

    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    with pytest.warns(ConvergenceWarning, match="Exceeded max iterations"):
        p_one_step, _ = npmle(left, right, max_iter=1, fit_method="em")
    npt.assert_allclose(p_one_step.sum(), 1.0, rtol=1e-12, atol=1e-12)


def test_scipy_fit_matches_interval_probabilities():
    from lifelines.exceptions import ConvergenceError

    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    p, _ = npmle(left, right, fit_method="scipy", tol=1e-10)
    npt.assert_allclose(p, [1 / 6, 1 / 3, 1 / 8, 3 / 8], atol=1e-5)
    npt.assert_allclose(p.sum(), 1.0)
    with pytest.raises(ConvergenceError, match="did not converge"):
        npmle(left, right, fit_method="scipy", max_iter=1)
    single, _ = npmle([1, 2], [3, 4], fit_method="scipy")
    npt.assert_array_equal(single, [1.0])
