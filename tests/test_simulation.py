import numpy as np
import pytest
import scipy.signal as signal

from EEGPhasePy.estimators import ETP, PHASTIMATE
from EEGPhasePy.simulation import simulate
from tests.helpers import StubEstimator

FS = 500
RT_FILTER = signal.firwin(80, [8, 12], fs=FS, pass_zero=False)
GT_FILTER = signal.firwin(300, [8, 12], fs=FS, pass_zero=False)


class LastSampleEstimator(StubEstimator):
    '''
    Reports the last sample of each window as its "phase" and is always at
    target, so the simulation's bookkeeping can be checked exactly
    '''

    def estimate_phase(self, data):
        return float(np.asarray(data)[-1])

    def predict(self, data, target_phase, tolerance=5):
        return self._prediction(self.estimate_phase(data), target_phase,
                                360)


def alpha(seconds, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / FS)
    return np.sin(2 * np.pi * 10 * t) + rng.normal(0, noise, len(t))


def test_simulate_is_causal_and_applies_latency_and_refractory():
    estimator = LastSampleEstimator(RT_FILTER, GT_FILTER, FS)
    data = np.arange(5000, dtype=float)
    window_len = int(estimator.window_len / 1000 * FS)

    result = simulate(estimator, data, 0, packet_size=10, latency=7,
                      refractory=300)

    # each window ends with the sample before the decision: no future data
    np.testing.assert_array_equal(result.estimated_phases,
                                  result.decision_samples - 1)
    # decisions happen at packet boundaries, once a full window is in
    assert np.all(result.decision_samples % 10 == 0)
    assert result.decision_samples[0] == window_len
    np.testing.assert_array_equal(result.triggers,
                                  result.decision_samples + 7)
    assert np.all(np.diff(result.triggers) >= 300)
    # the next decision is the first packet that can still respect the
    # refractory period
    assert np.all(np.diff(result.triggers) < 300 + 10)
    assert result.triggers[-1] < len(data)


def test_simulate_start_and_validation():
    estimator = LastSampleEstimator(RT_FILTER, GT_FILTER, FS)
    data = np.arange(2000, dtype=float)

    assert simulate(estimator, data, 0, start=400).decision_samples[0] == 400
    with pytest.raises(ValueError, match='start must be at least 250'):
        simulate(estimator, data, 0, start=10)
    with pytest.raises(ValueError, match='data is too short'):
        simulate(estimator, data[:100], 0)
    with pytest.raises(ValueError, match='packet_size must be at least 1'):
        simulate(estimator, data, 0, packet_size=0)
    with pytest.raises(TypeError, match='latency must be an int'):
        simulate(estimator, data, 0, latency=1.5)
    with pytest.raises(TypeError, match='must be an EEGPhasePy Estimator'):
        simulate(object(), data, 0)


def test_simulate_etp_schedules_after_latency():
    etp = ETP(RT_FILTER, GT_FILTER, FS).fit(alpha(200), min_ipi=FS // 12)
    data = alpha(60, seed=1)

    result = simulate(etp, data, 90, packet_size=5, latency=20,
                      refractory=FS)

    waits = result.triggers - result.decision_samples
    assert np.all(waits >= 20)
    assert np.all(np.diff(result.triggers) >= FS)
    assert len(result.triggers) > 40
    stats = etp.compute_phase_stats(data, result.triggers, target_phase=90)
    assert stats['accuracy'] > 0.85
    assert stats['v_test'].pvalue < 1e-6


def test_simulate_phastimate_hits_target():
    phastimate = PHASTIMATE(RT_FILTER, GT_FILTER, FS, ar_order=15)
    data = alpha(30, seed=2)

    result = simulate(phastimate, data, 180, tolerance=10, packet_size=2,
                      refractory=FS // 2)

    assert len(result.triggers) > 30
    assert phastimate.phase_accuracy_from_triggers(
        data, result.triggers, 180) > 0.85


def test_simulate_refractory_jitter():
    estimator = LastSampleEstimator(RT_FILTER, GT_FILTER, FS)
    data = np.arange(20000, dtype=float)

    result = simulate(estimator, data, 0, refractory=300,
                      refractory_jitter=50, random_state=0)
    gaps = np.diff(result.triggers)
    assert np.all((gaps >= 300) & (gaps <= 350))
    assert len(np.unique(gaps)) > 5

    again = simulate(estimator, data, 0, refractory=300,
                     refractory_jitter=50, random_state=0)
    np.testing.assert_array_equal(result.triggers, again.triggers)
