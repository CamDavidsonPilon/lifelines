# -*- coding: utf-8 -*-
import pytest
from lifelines.fitters.npmle import (
    npmle,
    is_subset,
    create_turnbull_intervals,
    interval,
    reconstruct_survival_function,
    npmle_qth_survival_times,
)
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


def test_npmle_with_weights_is_identical_if_uniform_weights():
    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    weights = 2 * np.ones_like(right)
    npt.assert_allclose(npmle(left, right, verbose=True)[0], np.array([0.16667016, 0.33332984, 0.125, 0.375]), rtol=1e-4)


def test_npmle_with_weights():
    sol = np.array([0.2051282, 0.4102564, 0.0961539, 0.2884615])

    left, right = [1, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 8, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    weights = np.array([2, 2, 2, 1, 1, 1, 1, 1, 1, 1])
    npt.assert_allclose(npmle(left, right, weights=weights)[0], sol, rtol=1e-4)

    left, right = [1, 1, 8, 8, 8, 8, 7, 7, 17, 37, 46, 46, 45], [7, 7, 8, 8, 10, 10, 16, 14, np.inf, 44, np.inf, np.inf, np.inf]
    npt.assert_allclose(npmle(left, right)[0], sol, rtol=1e-4)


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


@pytest.mark.xfail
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


def test_interval_censored_median_bounds_and_timeline_invariance():
    left = [1.0, 1.0, 5.0]
    right = [3.0, 3.0, 6.0]

    kmf = KaplanMeierFitter().fit_interval_censoring(left, right)
    expected = pd.DataFrame(
        [[3.0, 1.0]],
        index=[0.5],
        columns=["NPMLE_estimate_upper", "NPMLE_estimate_lower"],
    )
    pd.testing.assert_frame_equal(kmf.median_survival_time_, expected)
    pd.testing.assert_frame_equal(kmf.percentile(0.5), expected)

    # Invariant to custom timeline resolution
    kmf_dense = KaplanMeierFitter().fit_interval_censoring(left, right, timeline=np.linspace(0, 10, 101))
    pd.testing.assert_frame_equal(kmf_dense.median_survival_time_, expected)

    # Multiple percentiles match the right-continuous Turnbull envelope
    expected_quantiles = pd.DataFrame(
        [[6.0, 5.0], [3.0, 1.0], [3.0, 1.0]],
        index=[0.25, 0.5, 0.75],
        columns=["NPMLE_estimate_upper", "NPMLE_estimate_lower"],
    )
    pd.testing.assert_frame_equal(kmf.percentile([0.25, 0.5, 0.75]), expected_quantiles)


def test_interval_censored_median_crossing_in_last_finite_interval():
    kmf = KaplanMeierFitter().fit_interval_censoring(
        lower_bound=[1.0, 5.0, 5.0],
        upper_bound=[3.0, 6.0, 6.0],
    )
    npt.assert_allclose(kmf.median_survival_time_.loc[0.5].values, [6.0, 5.0])

    kmf_single = KaplanMeierFitter().fit_interval_censoring(lower_bound=[1.0], upper_bound=[3.0])
    npt.assert_allclose(kmf_single.median_survival_time_.loc[0.5].values, [3.0, 1.0])


def test_interval_censored_median_matches_standard_km_for_exact_and_right_censored():
    for durations in ([1.0, 1.0, 5.0], [1.0, 5.0, 5.0]):
        kmf_rc = KaplanMeierFitter().fit(durations, [1] * len(durations))
        kmf_ic = KaplanMeierFitter().fit_interval_censoring(durations, durations)
        npt.assert_allclose(
            kmf_ic.median_survival_time_.loc[0.5].values,
            [kmf_rc.median_survival_time_, kmf_rc.median_survival_time_],
        )

    durations = [10.0, 15.0, 20.0, 25.0, 30.0]
    events = [1, 0, 1, 0, 1]
    upper = [t if e else np.inf for t, e in zip(durations, events)]
    kmf_rc = KaplanMeierFitter().fit(durations, events)
    kmf_ic = KaplanMeierFitter().fit_interval_censoring(durations, upper)
    npt.assert_allclose(
        kmf_ic.median_survival_time_.loc[0.5].values,
        [kmf_rc.median_survival_time_, kmf_rc.median_survival_time_],
    )


def test_interval_censored_median_right_censored_tail():
    kmf = KaplanMeierFitter().fit_interval_censoring(
        lower_bound=[10.0, 10.0, 30.0, 30.0, 30.0],
        upper_bound=[20.0, 20.0, np.inf, np.inf, np.inf],
    )
    assert np.isinf(kmf.median_survival_time_.loc[0.5, "NPMLE_estimate_upper"])
    assert kmf.median_survival_time_.loc[0.5, "NPMLE_estimate_lower"] == 30.0


def test_npmle_qth_survival_times_edge_cases():
    intervals = [interval(1.0, 2.0), interval(10.0, 20.0), interval(25.0, 28.0), interval(30.0, 40.0)]
    probs = np.array([0.0, 0.6, 0.0, 0.4])

    res = npmle_qth_survival_times([0.0, 0.5, 0.5, 1.0], probs, intervals, label="test")
    expected = pd.DataFrame(
        [[40.0, 30.0], [20.0, 10.0], [20.0, 10.0], [0.0, 0.0]],
        index=[0.0, 0.5, 0.5, 1.0],
        columns=["test_upper", "test_lower"],
    )
    pd.testing.assert_frame_equal(res, expected)

    with pytest.raises(ValueError, match="q must be between 0 and 1"):
        npmle_qth_survival_times(1.5, probs, intervals)

    with pytest.raises(ValueError, match="q must be between 0 and 1"):
        npmle_qth_survival_times(-0.1, probs, intervals)
