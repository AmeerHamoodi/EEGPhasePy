import numpy as np
import pytest
import scipy.stats

from EEGPhasePy import stats


def test_resultant_vector_length_extremes():
    assert stats.resultant_vector_length([10, 10, 10]) == pytest.approx(1)
    assert stats.resultant_vector_length([0, 90, 180, 270]) == \
        pytest.approx(0, abs=1e-12)
    assert np.isnan(stats.resultant_vector_length([]))


def test_circular_std_is_sqrt_minus_two_log_r():
    rng = np.random.default_rng(0)
    phase = rng.vonmises(0, 4, 200)
    r = stats.resultant_vector_length(phase, degree=False)
    assert stats.circular_std(phase, degree=False) == \
        pytest.approx(np.sqrt(-2 * np.log(r)))
    assert stats.circular_std(np.rad2deg(phase)) == \
        pytest.approx(np.rad2deg(scipy.stats.circstd(phase)))


def test_circular_mean_wraps():
    assert stats.circular_mean([350, 10]) == pytest.approx(0, abs=1e-9) or \
        stats.circular_mean([350, 10]) == pytest.approx(360)
    assert stats.circular_mean([170, 190]) == pytest.approx(180)


def test_rayleigh_test():
    rng = np.random.default_rng(1)
    uniform = rng.uniform(0, 360, 500)
    concentrated = np.rad2deg(rng.vonmises(0, 2, 500))

    assert stats.rayleigh_test(uniform).pvalue > 0.01
    result = stats.rayleigh_test(concentrated)
    assert result.pvalue < 1e-10
    r = stats.resultant_vector_length(concentrated)
    assert result.statistic == pytest.approx(500 * r ** 2)

    # for large n the p-value approaches exp(-Z)
    weak = np.rad2deg(rng.vonmises(0, 0.1, 2000))
    weak_result = stats.rayleigh_test(weak)
    assert weak_result.pvalue == pytest.approx(
        np.exp(-weak_result.statistic), rel=0.05)

    assert all(np.isnan(stats.rayleigh_test([])))


def test_v_test():
    rng = np.random.default_rng(2)
    around_90 = np.rad2deg(rng.vonmises(np.pi / 2, 2, 100))

    assert stats.v_test(around_90, 90).pvalue < 1e-6
    # concentrated, but opposite to the target
    assert stats.v_test(around_90, 270).pvalue > 0.99
    assert stats.v_test(around_90, 90, degree=True) == pytest.approx(
        stats.v_test(np.deg2rad(around_90), np.pi / 2, degree=False))

    n = len(around_90)
    v = np.sum(np.cos(np.deg2rad(around_90 - 90)))
    assert stats.v_test(around_90, 90).statistic == \
        pytest.approx(v * np.sqrt(2 / n))


def test_bootstrap_ci_contains_mean_and_handles_wrap():
    rng = np.random.default_rng(3)
    phase = np.rad2deg(rng.vonmises(0, 4, 300)) % 360
    ci = stats.bootstrap_mean_phase_ci(phase, n_bootstrap=2000,
                                       random_state=0)
    # the interval crosses 0 degrees, so low > high
    assert ci.low > 180 > ci.high
    width = (ci.high - ci.low) % 360
    assert 0 < width < 30

    shifted = stats.bootstrap_mean_phase_ci((phase + 180) % 360,
                                            n_bootstrap=2000,
                                            random_state=0)
    assert shifted.low == pytest.approx((ci.low + 180) % 360)
    assert shifted.high == pytest.approx((ci.high + 180) % 360)

    assert stats.bootstrap_mean_phase_ci(phase, n_bootstrap=500,
                                         random_state=1) == \
        stats.bootstrap_mean_phase_ci(phase, n_bootstrap=500,
                                      random_state=1)
    assert all(np.isnan(stats.bootstrap_mean_phase_ci([5])))


@pytest.mark.parametrize('kwargs, error', [
    ({'confidence': 1}, ValueError),
    ({'confidence': 0}, ValueError),
    ({'n_bootstrap': 0}, ValueError),
    ({'n_bootstrap': 10.5}, TypeError),
])
def test_bootstrap_ci_validation(kwargs, error):
    with pytest.raises(error):
        stats.bootstrap_mean_phase_ci([1, 2, 3], **kwargs)


def test_stats_reject_non_numeric_phases():
    with pytest.raises(TypeError, match='phase must contain real numeric'):
        stats.rayleigh_test('abc')
    with pytest.raises(ValueError, match='phase must be a 1D array'):
        stats.resultant_vector_length([[1, 2]])


def test_angular_error_is_signed_and_wrapped():
    np.testing.assert_allclose(
        stats.angular_error([10, 350, 351, 90, 0], [350, 10, 0, 45, 180]),
        [20, -20, -9, 45, -180])
    np.testing.assert_allclose(
        stats.angular_error([0.1], [2 * np.pi - 0.1], degree=False), [0.2])
    # the modulo of a tiny negative number rounds up to the full circle
    error = stats.angular_error([180 - 1e-14, 180.0], [0, 1e-20])
    assert np.all((error >= -180) & (error < 180))


def test_mean_angular_error():
    assert stats.mean_angular_error([10, 350], [0, 0]) == pytest.approx(10)
    assert stats.mean_angular_error([0], [180]) == pytest.approx(180)
    assert stats.mean_angular_error([0.0], [np.pi], degree=False) == \
        pytest.approx(np.pi)
    assert np.isnan(stats.mean_angular_error([], []))
    with pytest.raises(ValueError, match='same length'):
        stats.mean_angular_error([1, 2], [1])
    with pytest.raises(TypeError, match='reference must contain real'):
        stats.angular_error([1], ['a'])
