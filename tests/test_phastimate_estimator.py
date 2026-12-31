from EEGPhasePy.estimators import PHASTIMATE
import pytest
import numpy as np
import scipy.signal as signal



def test_phastimate_construct():
    rt_filter = signal.firwin(200, [8, 12], pass_zero=False, fs=500)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=500)

    phastimate_paramset = [
        [rt_filter, gt_filter, 500, 500, 40, 1.5],
        [rt_filter, gt_filter, 500, 500, 40, 35]
    ]

    phastimate_output = [
        [TypeError, 'must be an int'],
        False
    ]

    for i, paramset in enumerate(phastimate_paramset):
        if isinstance(phastimate_output[i], list):
            with pytest.raises(phastimate_output[i][0], match=r"" + phastimate_output[i][1] + ""):
                phastimate = PHASTIMATE(*paramset)
        else:
            phastimate = PHASTIMATE(*paramset)


def test_phastimate_predict():
    fs = 500
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=fs)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=fs)

    phastimate = PHASTIMATE(rt_filter, gt_filter, fs,
                            ar_order=12, window_edge=64)

    time_data = np.arange(0, 2, 1/fs)

    clean_signal = np.sin(2 * np.pi * 10 * time_data)
    ground_truth_phase = np.angle(signal.hilbert(clean_signal), deg=True) % 360

    # local seeded generator so the result does not depend on test ordering
    # (other test modules reseed the global numpy RNG on import)
    rng = np.random.default_rng(123)
    minimally_noisy_alpha = clean_signal + \
        rng.normal(0, 0.1, size=len(time_data))

    phastimate_predict_paramset = [
        [100, 25],
        [minimally_noisy_alpha, [25]],
        [[minimally_noisy_alpha], 25],
        [minimally_noisy_alpha, 25, [100]],
        [minimally_noisy_alpha[-500:-250], ground_truth_phase[-220], 10],
        [minimally_noisy_alpha[-500:-250], ground_truth_phase[-250], 10],
        [minimally_noisy_alpha[-470:-220], ground_truth_phase[-220], 10],
        [minimally_noisy_alpha[-470:-220], ground_truth_phase[-200], 0.5],
    ]

    phastimate_output = [
        [ValueError, "must be a 1D array, got a scalar"],
        [TypeError, "must be a real number"],
        [ValueError, "must be a 1D array"],
        [TypeError, "must be a real number"],
        np.False_,
        np.True_,
        np.True_,
        np.False_
    ]

    for i, param_set in enumerate(phastimate_predict_paramset):
        if isinstance(phastimate_output[i], list) and (phastimate_output[i][0] == ValueError or phastimate_output[i][0] == TypeError):
            with pytest.raises(phastimate_output[i][0], match=r"" + phastimate_output[i][1] + ""):
                phase_match = phastimate.predict(*param_set)
        else:
            phase_match = phastimate.predict(*param_set)
            assert phase_match.is_at_target == phastimate_output[i]


def test_phastimate_ar_fit_is_stable():
    fs = 500
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=fs)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=fs)

    phastimate = PHASTIMATE(rt_filter, gt_filter, fs, ar_order=30)

    edge = int((phastimate.window_edge / 1000) * fs)
    window_len = int((phastimate.window_len / 1000) * fs)
    time_data = np.arange(window_len) / fs
    rng = np.random.default_rng(0)

    for _ in range(100):
        window = np.sin(2 * np.pi * 10 * time_data + rng.uniform(0, 2 * np.pi)) + \
            rng.normal(0, 2, size=window_len)
        filtered_data = phastimate._filter_data(rt_filter, window)[edge:-edge]

        ar_params = phastimate._fit_ar(filtered_data)
        poles = np.roots(np.concatenate([[1], -ar_params]))

        assert np.all(np.abs(poles) < 1)


@pytest.mark.parametrize("phase, target_phase, expected", [
    (354, 2, False),
    (1, 358, True),
    (359, 2, True),
    (3, -2, True),
    (180, 0, False),
    (90, 92, True),
    (90, 96, False),
    (2, 362, True),
])
def test_phastimate_predict_wraps_around(monkeypatch, phase, target_phase, expected):
    fs = 500
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=fs)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=fs)

    phastimate = PHASTIMATE(rt_filter, gt_filter, fs)

    # pin the estimated phase so only the tolerance comparison is under test
    monkeypatch.setattr(signal, "hilbert",
                        lambda x: np.full(len(x), np.exp(1j * np.deg2rad(phase))))

    assert phastimate.predict(np.ones(250), target_phase, 5).is_at_target \
        is expected


def test_phastimate_estimate_phase():
    fs = 500
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=fs)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=fs)

    phastimate = PHASTIMATE(rt_filter, gt_filter, fs,
                            ar_order=12, window_edge=64)

    time_data = np.arange(0, 2, 1/fs)
    clean_signal = np.sin(2 * np.pi * 10 * time_data)
    ground_truth_phase = np.angle(signal.hilbert(clean_signal), deg=True) % 360

    rng = np.random.default_rng(123)
    noisy_alpha = clean_signal + rng.normal(0, 0.1, size=len(time_data))

    with pytest.raises(ValueError, match=r"must be a 1D array, got a scalar"):
        phastimate.estimate_phase(100)
    with pytest.raises(ValueError, match=r"must be a 1D array"):
        phastimate.estimate_phase([noisy_alpha])

    for end in [750, 780, 800]:
        window = noisy_alpha[end - 250:end]
        phase = phastimate.estimate_phase(window)

        assert isinstance(phase, float)
        assert 0 <= phase < 360
        # phase refers to the sample immediately after the window
        assert abs((phase - ground_truth_phase[end] + 180) % 360 - 180) < 15

        prediction = phastimate.predict(window, phase, 0.5)
        assert type(prediction.is_at_target) is bool
        assert prediction.is_at_target
        assert prediction.phase == phase
        assert prediction.samples_until_target is None


def _optimizer_fixture(seconds=6, fs=500):
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=fs)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=fs)
    phastimate = PHASTIMATE(rt_filter, gt_filter, fs,
                            window_edge=40, ar_order=10)
    rng = np.random.default_rng(0)
    time_data = np.arange(0, seconds, 1/fs)
    data = np.sin(2 * np.pi * 10 * time_data) + \
        rng.normal(0, 0.5, len(time_data))
    return phastimate, data


def test_phastimate_rejects_ar_order_too_large_for_window():
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=500)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=500)

    # 500 ms at 500 Hz = 250 samples, minus 2 x 20 edge samples = 210
    with pytest.raises(ValueError, match="ar_order \\(210\\) must be smaller"):
        PHASTIMATE(rt_filter, gt_filter, 500, ar_order=210)
    with pytest.raises(ValueError, match="ar_order must be at least 1"):
        PHASTIMATE(rt_filter, gt_filter, 500, ar_order=0)

    phastimate = PHASTIMATE(rt_filter, gt_filter, 500, ar_order=209)
    phastimate.ar_order = 500
    with pytest.raises(ValueError, match="must be smaller"):
        phastimate.estimate_phase(np.ones(250))


def test_phastimate_ar_forecast_matches_recursion():
    rng = np.random.default_rng(1)
    data = rng.normal(size=200)
    ar_params = np.array([0.5, -0.3, 0.1])

    expected = list(data[-3:])
    for _ in range(20):
        expected.append(np.dot(ar_params, expected[-3:][::-1]))

    np.testing.assert_allclose(
        PHASTIMATE._ar_forecast(data, ar_params, 20), expected[3:])


def test_phastimate_fit_ar_matches_biased_yule_walker():
    phastimate, data = _optimizer_fixture()
    window = data[:300]

    centred = window - window.mean()
    autocorr = np.array([centred[:len(centred) - k] @ centred[k:]
                         for k in range(6)]) / len(centred)
    toeplitz = autocorr[np.abs(np.subtract.outer(range(5), range(5)))]
    expected = np.linalg.solve(toeplitz, autocorr[1:])

    np.testing.assert_allclose(phastimate._fit_ar(window, 5), expected)
    assert np.all(phastimate._fit_ar(np.zeros(100), 5) == 0)


@pytest.mark.parametrize("kwargs, message", [
    (dict(method="Bayesian"), "method must be one of"),
    (dict(method="genetic", objective="accuracy"), "objective must be one of"),
    (dict(validation_split=1.0), "validation_split must be less than 1"),
    (dict(ar_order_bounds=(1, 1000)), "must be smaller"),
    (dict(edge_bounds=(30, 10)), "low <= high"),
    (dict(method="genetic", sol_per_pop=4, num_parents_mating=5),
     "num_parents_mating must be <= sol_per_pop"),
])
def test_phastimate_optimize_validates_arguments(kwargs, message):
    phastimate, data = _optimizer_fixture()
    with pytest.raises(ValueError, match=message):
        phastimate.optimize_parameters(data, **kwargs)


def test_phastimate_optional_dependency_message():
    from EEGPhasePy.estimators import phastimate as module

    with pytest.raises(ImportError, match=r"eegphasepy\[optimize\]"):
        module._import_optional("eegphasepy_missing_module", "missing")


@pytest.mark.parametrize("method, budget", [
    ("bayesian", dict(init_points=3, n_iter=2)),
    ("genetic", dict(num_generations=2, sol_per_pop=4,
                     num_parents_mating=2)),
])
def test_phastimate_optimize_parameters(method, budget):
    pytest.importorskip("bayes_opt" if method == "bayesian" else "pygad")
    phastimate, data = _optimizer_fixture()

    result = phastimate.optimize_parameters(
        data, method, validation_split=0.25, step=40,
        edge_bounds=(10, 50), ar_order_bounds=(2, 40),
        random_state=0, **budget)

    assert set(result) == {'window_edge', 'ar_order', 'score',
                           'validation_score', 'n_evaluations', 'objective'}
    assert 10 <= result['window_edge'] <= 50
    assert 2 <= result['ar_order'] <= 40
    assert phastimate.window_edge == result['window_edge']
    assert phastimate.ar_order == result['ar_order']
    # clean 10 Hz signal: well above chance (0.5)
    assert result['score'] > 0.8
    assert result['validation_score'] > 0.8

    # same seed, same result
    repeat, _ = _optimizer_fixture()
    assert repeat.optimize_parameters(
        data, method, validation_split=0.25, step=40,
        edge_bounds=(10, 50), ar_order_bounds=(2, 40),
        random_state=0, **budget) == result


def test_phastimate_optimize_does_not_modify_estimator_on_error(
        monkeypatch):
    pytest.importorskip("bayes_opt")
    phastimate, data = _optimizer_fixture()
    calls = []

    def failing_score(*args, **kwargs):
        calls.append(args)
        if len(calls) > 1:
            raise KeyboardInterrupt
        return 0.5

    monkeypatch.setattr(phastimate, "_score", failing_score)
    with pytest.raises(KeyboardInterrupt):
        phastimate.optimize_parameters(data, init_points=3, n_iter=0,
                                       random_state=0)

    assert phastimate.window_edge == 40
    assert phastimate.ar_order == 10


def test_phastimate_trigger_accuracy_objective():
    phastimate, data = _optimizer_fixture()
    windows = phastimate._prepare_windows(data, step=2)
    settings = dict(objective="trigger_accuracy", tolerance=10)

    trough = phastimate._score(windows, 40, 10, target_phase=180,
                               min_triggers=1, **settings)
    assert trough > 0.8
    # too few triggers scores 0
    assert phastimate._score(windows, 40, 10, target_phase=180,
                             min_triggers=10_000, **settings) == 0.0


def test_phastimate_fit_is_noop_without_method():
    rt_filter = signal.firwin(80, [8, 12], pass_zero=False, fs=500)
    gt_filter = signal.firwin(300, [8, 12], pass_zero=False, fs=500)
    phastimate = PHASTIMATE(rt_filter, gt_filter, 500.0,
                            ar_order=np.int64(20))
    assert phastimate.ar_order == 20

    before = phastimate.get_params()
    assert phastimate.fit(np.zeros(1000)) is phastimate
    assert phastimate.get_params() == before

    with pytest.raises(TypeError, match='need a method'):
        phastimate.fit(np.zeros(1000), n_iter=3)
    with pytest.raises(TypeError, match='training_data must contain real'):
        phastimate.fit('abc')


def test_phastimate_fit_with_method_optimizes():
    pytest.importorskip("bayes_opt")
    phastimate, data = _optimizer_fixture()
    phastimate.fit(data, method="bayesian", init_points=2, n_iter=0,
                   random_state=0)
    result = phastimate.optimization_result
    assert phastimate.window_edge == result['window_edge']
    assert phastimate.ar_order == result['ar_order']
    assert f"ar_order={result['ar_order']}" in repr(phastimate)


def test_phastimate_horizon_zero_matches_reference():
    phastimate, data = _optimizer_fixture()
    edge = 20  # 40 ms at 500 Hz

    for start in range(0, 2000, 137):
        window = data[start:start + 250]
        # the algorithm as it was before ``horizon`` was added
        trimmed = signal.filtfilt(
            phastimate.real_time_filter, 1.0, window)[edge:-edge]
        forecast = phastimate._ar_forecast(
            trimmed, phastimate._fit_ar(trimmed), 2 * edge)
        analytic = signal.hilbert(np.concatenate([trimmed, forecast]))
        expected = float(np.angle(analytic[-edge], deg=True) % 360)

        assert phastimate.estimate_phase(window) == expected
        assert phastimate.estimate_phase(window, horizon=0) == expected


@pytest.mark.parametrize("horizon", [1, 5, 20, 35, 60])
def test_phastimate_horizon(horizon):
    # 20 samples is the edge: horizons on both sides of it must work
    phastimate, _ = _optimizer_fixture()
    time_data = np.arange(0, 2, 1 / 500)
    phases = (360 * 10 * time_data) % 360
    data = np.cos(np.deg2rad(phases)) + \
        np.random.default_rng(0).normal(0, 0.05, len(time_data))

    for end in range(300, 900, 83):
        phase = phastimate.estimate_phase(data[end - 250:end], horizon)
        error = (phase - phases[end + horizon] + 180) % 360 - 180
        assert abs(error) < 20


def test_phastimate_horizon_validation():
    phastimate, data = _optimizer_fixture()
    with pytest.raises(ValueError, match='horizon must be at least 0'):
        phastimate.estimate_phase(data[:250], horizon=-1)
    with pytest.raises(TypeError, match='horizon must be an int'):
        phastimate.estimate_phase(data[:250], horizon=1.5)
