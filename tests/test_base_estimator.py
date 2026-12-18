from tests.helpers import StubEstimator as Estimator
import pytest
import numpy as np
import scipy.signal as signal


real_time_filter_fir = signal.firwin(128, [8, 13], fs=2048, pass_zero=False)
real_time_filter_iir = signal.butter(3, [8, 13], btype="bandpass", fs=2048)

ground_truth_filter_fir = signal.firwin(300, [8, 13], fs=2048, pass_zero=False)
ground_truth_filter_iir = signal.butter(3, [8, 13], btype="bandpass", fs=2048)

param_to_prop_map = ["real_time_filter", "ground_truth_filter",
                     "sampling_rate", "window_len", "window_edge"]


def construct_estimator_with_paramset(param_set):
    '''
    Constructs the Estimator class with passed in parameters and returns the constructed Estimator object

    Parameters
    ----------

    param_set : array
        Array of parameters in order to pass into Estimator

    -------
    Returns
    -------

    estimator : the constructed Estimator object  
    '''

    if len(param_set) == 3:
        return Estimator(param_set[0], param_set[1], param_set[2])
    else:
        return Estimator(param_set[0], param_set[1], param_set[2], window_len=param_set[3], window_edge=param_set[4])


def test_estimator_construct():
    estimator_parameter_sets = [
        [real_time_filter_fir, ground_truth_filter_fir, 2048],  # pass
        [real_time_filter_iir, ground_truth_filter_iir, 2048],  # pass
        [real_time_filter_fir, ground_truth_filter_fir, 2048.5],  # fail
        [real_time_filter_fir, 1, 2048],  # fail
        [1, ground_truth_filter_fir, 2048],  # fail
        [real_time_filter_fir, ground_truth_filter_fir, 2048, 1000, 80],  # pass
        [real_time_filter_fir, ground_truth_filter_fir, 2048, 1200.2, 60],  # fail
        [real_time_filter_fir, ground_truth_filter_fir, 2048, 1000, 74.3],  # fail
        [np.zeros((1, 1, 1)), ground_truth_filter_fir, 2048],  # fail
        [real_time_filter_iir, np.zeros((1, 1, 1)), 2048],  # fail
    ]
    estimator_parameter_outputs = [
        False,
        False,
        [TypeError, "sampling_rate must be an int"],
        [ValueError, "ground_truth_filter must be a 1D or 2D array, got a scalar"],
        [ValueError, "real_time_filter must be a 1D or 2D array, got a scalar"],
        False,
        [TypeError, "must be an int"],
        [TypeError, "must be an int"],
        [ValueError, "must be a 1D or 2D array"],
        [ValueError, "must be a 1D or 2D array"]
    ]

    for i, param_set in enumerate(estimator_parameter_sets):
        if not type(estimator_parameter_outputs[i]) == bool:
            with pytest.raises(estimator_parameter_outputs[i][0], match=r"" + estimator_parameter_outputs[i][1] + ""):
                construct_estimator_with_paramset(param_set)
        else:
            etp = construct_estimator_with_paramset(param_set)
            for j, prop in enumerate(param_to_prop_map[:len(param_set)]):
                if hasattr(param_set[j], '__len__'):
                    assert (np.array(getattr(etp, prop)) ==
                            np.array(param_set[j])).all()
                else:
                    assert getattr(etp, prop) == param_set[j]


def test_estimator_get_phase_at_triggers():
    trigger_param_sets = [
        [np.zeros((1000, 2)), [1, 2, 3, 4]],
        [np.zeros(1000), [[1, 2, 3, 4]]],
        [1, [1, 2, 3, 4]],
        [np.zeros(1000), 1],
        [np.zeros(1000), [1, 2, 3, 4], 1],
        [np.zeros(1000), [1, 2, 3, 4], True],
        [np.zeros(1000), [1, 2, 3, 4], True, 1],
        [np.zeros(1000), [1, 2, 3, 4], True, True],
        [np.sin(2 * np.pi * 5 * np.arange(0, 2, 1/500)), [125, 225], False,
         False],
        [np.sin(2 * np.pi * 5 * np.arange(0, 2, 1/500)), [238, 338, 438], True],
        [np.sin(2 * np.pi * 5 * np.arange(0, 2, 1/500)),
         [238, 121, 221], True, True],
        [np.sin(2 * np.pi * 5 * np.arange(0, 2, 1/500)),
         [238, 121, 221], False, True],
    ]

    trigger_param_outputs = [
        [ValueError, "must be a 1D array"],
        [ValueError, "must be a 1D array"],
        [ValueError, "must be a 1D array, got a scalar"],
        [ValueError, "must be a 1D array, got a scalar"],
        [TypeError, "must be a bool"],
        False,
        [TypeError, "must be a bool"],
        False,
        [0, 0],
        [45, 45, 45],
        [45, 345, 345],
        [0.25*np.pi, 6.02, 6.02]
    ]

    custom_filter = signal.firwin(100, [1, 5], fs=500, pass_zero=False)
    estimator = Estimator(custom_filter, custom_filter, 500)
    for i, param_set in enumerate(trigger_param_sets):
        if isinstance(trigger_param_outputs[i], list) and (trigger_param_outputs[i][0] == ValueError or trigger_param_outputs[i][0] == TypeError):
            with pytest.raises(trigger_param_outputs[i][0], match=r"" + trigger_param_outputs[i][1] + ""):
                phase = estimator.get_phase_from_triggers(*param_set)
        elif isinstance(trigger_param_outputs[i], list):
            phase = estimator.get_phase_from_triggers(*param_set)

            for j, true_phase in enumerate(trigger_param_outputs[i]):
                if true_phase <= 2*np.pi:
                    assert np.abs(phase[j]) == pytest.approx(
                        true_phase, abs=0.1)
                else:
                    assert np.abs(phase[j]) == pytest.approx(true_phase, abs=6)
        else:
            phase = estimator.get_phase_from_triggers(*param_set)


def test_estimator_compute_phase_stats():
    # local generator so the noise does not depend on test ordering. Seed 123
    # reproduces the draw this test was written against
    rng = np.random.RandomState(123)
    phase_param_sets = [
        [np.sin(2 * np.pi * 5 * np.arange(0, 10, 1/500)),
         [75, 175, 275, 375, 475, 575]],
        [np.sin(2 * np.pi * 5 * np.arange(0, 2, 1/500)) +
         rng.normal(0, 1, size=1000), [75, 175, 275]],
    ]

    trigger_param_outputs = [
        [180, 0],
        [180, 1]
    ]

    custom_filter = signal.firwin(100, [1, 5], fs=500, pass_zero=False)
    estimator = Estimator(custom_filter, custom_filter, 500)
    for i, param_set in enumerate(phase_param_sets):
        assert estimator.mean_phase_from_triggers(
            param_set[0], param_set[1], degree=True) == pytest.approx(trigger_param_outputs[i][0], abs=6)
        assert estimator.std_phase_from_triggers(
            param_set[0], param_set[1], degree=True) == pytest.approx(trigger_param_outputs[i][1], abs=15)


def test_plot_topomap_from_triggers(monkeypatch):
    estimator = Estimator(np.array([1.0]), np.array([1.0]), 100)
    data = np.arange(20).reshape(4, 5)
    triggers = np.array([1, 3])
    positions = np.array([
        [-1.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [0.0, -1.0],
    ])
    plotted = {}

    def capture_topomap(topomap_data, channel_positions):
        plotted['data'] = topomap_data
        plotted['positions'] = channel_positions
        return 'figure'

    monkeypatch.setattr(
        'EEGPhasePy.estimators.estimator.plot_topomap', capture_topomap)

    result = estimator.plot_topomap_from_triggers(
        data, triggers, positions)

    assert result == 'figure'
    np.testing.assert_array_equal(
        plotted['data'], [[1, 6, 11, 16], [3, 8, 13, 18]])
    np.testing.assert_array_equal(plotted['positions'], positions)


def test_plot_topomap_from_triggers_rejects_out_of_range_sample():
    estimator = Estimator(np.array([1.0]), np.array([1.0]), 100)

    with pytest.raises(ValueError, match='outside data'):
        estimator.plot_topomap_from_triggers(
            np.ones((3, 5)), [5], np.ones((3, 2)))


def test_estimator_is_abstract():
    from EEGPhasePy.estimators import Estimator as AbstractEstimator
    with pytest.raises(TypeError, match='abstract'):
        AbstractEstimator(real_time_filter_fir, ground_truth_filter_fir, 2048)


@pytest.mark.parametrize('sampling_rate', [1000, 1000.0, np.int64(1000),
                                           np.float64(1000)])
def test_estimator_accepts_mne_and_numpy_sampling_rates(sampling_rate):
    fir = signal.firwin(100, [8, 12], fs=1000, pass_zero=False)
    estimator = Estimator(fir, fir, sampling_rate)
    assert estimator.sampling_rate == 1000
    assert type(estimator.sampling_rate) is int


@pytest.mark.parametrize('kwargs', [{'window_len': np.int64(500)},
                                    {'window_edge': np.int32(40)},
                                    {'window_len': 500.0}])
def test_estimator_accepts_numpy_window_parameters(kwargs):
    fir = signal.firwin(100, [8, 12], fs=1000, pass_zero=False)
    Estimator(fir, fir, 1000, **kwargs)


def test_estimator_rejects_non_numeric_data():
    estimator = Estimator(np.array([1.0]), np.array([1.0]), 100)
    with pytest.raises(TypeError, match='data must contain real numeric'):
        estimator.get_phase_from_triggers('abcdef', [1])
    with pytest.raises(TypeError, match='data must contain real numeric'):
        estimator.get_phase_from_triggers({'a': 1}, [1])
    with pytest.raises(TypeError, match='degree must be a bool'):
        estimator.mean_phase_from_triggers(np.zeros(10), [1], degree=1)


def test_get_params_set_params_and_repr():
    estimator = Estimator(real_time_filter_fir, ground_truth_filter_iir,
                          2048, window_len=1000, window_edge=80)
    params = estimator.get_params()
    assert set(params) == set(param_to_prop_map)
    assert params['window_len'] == 1000

    clone = Estimator(**params)
    assert clone.get_params()['window_edge'] == 80

    assert estimator.set_params(window_edge=60) is estimator
    assert estimator.window_edge == 60

    with pytest.raises(ValueError, match='window_edge is too large'):
        estimator.set_params(window_edge=600)
    assert estimator.window_edge == 60
    with pytest.raises(ValueError, match='Invalid parameter'):
        estimator.set_params(ar_order=5)

    text = repr(estimator)
    assert text.startswith('StubEstimator(')
    assert '<FIR, 128 taps>' in text and 'window_edge=60' in text
    assert '<IIR (b, a), order 6>' in text


def test_get_waveforms_returns_array_and_reports_dropped(caplog):
    fs = 500
    custom_filter = signal.firwin(100, [1, 5], fs=fs, pass_zero=False)
    estimator = Estimator(custom_filter, custom_filter, fs)
    data = np.sin(2 * np.pi * 5 * np.arange(0, 2, 1 / fs))

    waveforms = estimator.get_waveforms_from_triggers(
        data, [100, 500, 900], 0.1, 0.1)
    assert isinstance(waveforms, np.ndarray)
    assert waveforms.shape == (3, 100)

    with caplog.at_level('WARNING'):
        waveforms, dropped = estimator.get_waveforms_from_triggers(
            data, [10, 500, 995], 0.1, 0.1, return_dropped=True)
    assert waveforms.shape == (1, 100)
    np.testing.assert_array_equal(dropped, [10, 995])
    assert 'Dropped 2 of 3 triggers' in caplog.text

    empty = estimator.get_waveforms_from_triggers(data, [], 0.1, 0.1)
    assert empty.shape == (0, 100)


def test_compute_phase_stats_reports_circular_statistics():
    fs = 500
    custom_filter = signal.firwin(100, [1, 5], fs=fs, pass_zero=False)
    estimator = Estimator(custom_filter, custom_filter, fs)
    data = np.sin(2 * np.pi * 5 * np.arange(0, 10, 1 / fs))
    triggers = np.arange(75, 4500, 100)  # all at a trough

    result = estimator.compute_phase_stats(data, triggers, target_phase=180,
                                           n_bootstrap=500, random_state=0)
    assert result['n_triggers'] == len(triggers)
    assert result['resultant_length'] == pytest.approx(1, abs=1e-3)
    assert result['resultant_length'] == pytest.approx(
        estimator.resultant_length_from_triggers(data, triggers))
    assert result['rayleigh'].pvalue < 1e-10
    assert result['v_test'].pvalue < 1e-10
    assert result['mean_ci'].low <= result['mean'] <= result['mean_ci'].high

    no_target = estimator.compute_phase_stats(data, triggers)
    assert no_target['v_test'] is None and no_target['mean_ci'] is None
