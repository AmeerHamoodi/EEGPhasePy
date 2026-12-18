import numpy as np
import pytest
import scipy.signal as signal

from EEGPhasePy.estimators import EPN, ETP
from EEGPhasePy.ground_truth import EnsembleGroundTruth
from tests.helpers import StubEstimator

FS = 500
RT_FILTER = signal.firwin(64, [8, 12], fs=FS, pass_zero=False)
GT_FILTER = signal.firwin(250, [8, 12], fs=FS, pass_zero=False)


def alpha(seconds=20, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / FS)
    return np.sin(2 * np.pi * 10 * t) + rng.normal(0, 0.3, len(t))


def test_single_filter_ensemble_matches_filter():
    data = alpha()
    triggers = np.arange(1000, 9000, 37)
    with_filter = StubEstimator(RT_FILTER, GT_FILTER, FS)
    with_ensemble = StubEstimator(RT_FILTER,
                                  EnsembleGroundTruth([GT_FILTER]), FS)

    np.testing.assert_allclose(
        with_ensemble.get_phase_from_triggers(data, triggers),
        with_filter.get_phase_from_triggers(data, triggers))


def test_ensemble_averages_analytic_signals():
    data = alpha()
    other = signal.butter(4, [7, 13], btype='bandpass', fs=FS, output='sos')
    ensemble = EnsembleGroundTruth([GT_FILTER, other], weights=[3, 1])

    expected = 0.75 * signal.hilbert(signal.filtfilt(GT_FILTER, 1, data)) + \
        0.25 * signal.hilbert(signal.sosfiltfilt(other, data))
    np.testing.assert_allclose(ensemble(data), expected)
    assert ensemble.margin == 250
    assert 'EnsembleGroundTruth' in repr(ensemble)


def test_ensemble_validation():
    with pytest.raises(TypeError, match='list or tuple'):
        EnsembleGroundTruth(np.array([GT_FILTER, GT_FILTER]))
    with pytest.raises(ValueError, match='at least one filter'):
        EnsembleGroundTruth([])
    with pytest.raises(ValueError, match=r'filters\[1\] must be a 1D or 2D'):
        EnsembleGroundTruth([GT_FILTER, np.zeros((2, 2, 2))])
    with pytest.raises(ValueError, match='one value per filter'):
        EnsembleGroundTruth([GT_FILTER], weights=[1, 2])


def test_callable_ground_truth_real_or_complex():
    data = alpha()
    triggers = np.arange(1000, 9000, 37)
    reference = StubEstimator(RT_FILTER, GT_FILTER, FS) \
        .get_phase_from_triggers(data, triggers)

    def real_ground_truth(x):
        return signal.filtfilt(GT_FILTER, 1, x)

    def complex_ground_truth(x):
        return signal.hilbert(signal.filtfilt(GT_FILTER, 1, x))

    for ground_truth in (real_ground_truth, complex_ground_truth):
        estimator = StubEstimator(RT_FILTER, ground_truth, FS)
        np.testing.assert_allclose(
            estimator.get_phase_from_triggers(data, triggers), reference)


def test_callable_ground_truth_wrong_shape():
    estimator = StubEstimator(RT_FILTER, lambda x: x[:-1], FS)
    with pytest.raises(ValueError, match='one value per sample'):
        estimator.get_phase_from_triggers(alpha(2), [10])


def test_estimators_fit_with_ensemble_ground_truth():
    ensemble = EnsembleGroundTruth([
        GT_FILTER, signal.firwin(400, [8, 12], fs=FS, pass_zero=False)])
    data = alpha(200)

    etp = ETP(RT_FILTER, ensemble, FS).fit(data, min_ipi=FS // 12)
    assert etp.period == pytest.approx(FS / 10, abs=2)

    epn = EPN(RT_FILTER, ensemble, FS).fit(data[:FS * 30], epochs=1,
                                          window_step=50, random_state=0)
    assert 0 <= epn.estimate_phase(data[-FS:]) < 360
