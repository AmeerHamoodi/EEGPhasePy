import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

from EEGPhasePy import offline, stats
from EEGPhasePy.offline import add_phase_metadata
from EEGPhasePy.spatial import HJORTH_NEIGHBORS, hjorth_laplacian

mne = pytest.importorskip('mne')
pd = pytest.importorskip('pandas')

# tests that are about a warning check for it with pytest.warns
pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

ALL_FEATURES = ['phase', 'phase_sincos', 'phase_bin', 'power', 'log_power',
                'phase_accuracy']
MOTOR = ['C3', *HJORTH_NEIGHBORS['C3']]


def simulate_rest(seconds, sfreq, seed=0, noise=0.5):
    '''
    Alpha rhythm in 1/f noise, about 10 microvolts (SD). Drawn frequency by frequency,
    so one seed gives the same signal at every sampling rate
    '''
    n_samples = int(seconds * sfreq)
    frequencies = np.fft.rfftfreq(n_samples, 1 / sfreq)[1:]
    draws = np.random.default_rng(seed).normal(size=(len(frequencies), 4))
    pink = (draws[:, 0] + 1j * draws[:, 1]) / np.sqrt(frequencies)
    alpha = (draws[:, 2] + 1j * draws[:, 3]) * \
        np.exp(-0.5 * ((frequencies - 10.3) / 0.7) ** 2)
    spectrum = np.concatenate([[0], noise * pink + alpha])
    return np.fft.irfft(spectrum, n_samples) * sfreq * np.sqrt(seconds) * 3


def pulse_samples(n_pulses, sfreq):
    '''Pulses 2.5 to 3 s apart, at the same times at every sampling rate'''
    jitter = np.random.default_rng(99).integers(0, 51, n_pulses) / 100
    seconds = 3 + 2.5 * np.arange(n_pulses) + jitter
    return np.round(seconds * sfreq).astype(int)


def make_raw(data, sfreq, ch_names=('C3',), montage=None):
    '''Raw from microvolts'''
    info = mne.create_info(list(ch_names), sfreq, 'eeg')
    raw = mne.io.RawArray(np.atleast_2d(data) * 1e-6, info, verbose=False)
    if montage is not None:
        raw.set_montage(montage)
    return raw


def make_epochs(raw, pulses, tmin=-1.6, tmax=0.5, **kwargs):
    events = np.column_stack([pulses, np.zeros_like(pulses),
                              np.ones_like(pulses)])
    kwargs = {'baseline': None, 'preload': True, 'verbose': False, **kwargs}
    return mne.Epochs(raw, events, tmin=tmin, tmax=tmax, **kwargs)


def simulate_epochs(n_epochs=40, sfreq=500, seed=0, **kwargs):
    data = simulate_rest(5 + 2.5 * n_epochs + 1, sfreq, seed)
    return make_epochs(make_raw(data, sfreq), pulse_samples(n_epochs, sfreq),
                       **kwargs)


def simulate_motor_epochs(n_epochs=40, sfreq=500, ch_names=MOTOR, **kwargs):
    data = [simulate_rest(5 + 2.5 * n_epochs + 1, sfreq, seed)
            for seed in range(len(ch_names))]
    raw = make_raw(data, sfreq, ch_names, kwargs.pop('montage', None))
    return make_epochs(raw, pulse_samples(n_epochs, sfreq), **kwargs)


@pytest.fixture(scope='module')
def shared_epochs():
    '''40 epochs at 500 Hz. Read-only, as add_phase_metadata copies'''
    return simulate_epochs()


@pytest.fixture(scope='module')
def shared_result(shared_epochs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return add_phase_metadata(shared_epochs, 'C3', features=ALL_FEATURES)


def assert_same_result(actual, expected):
    np.testing.assert_array_equal(actual.phase, expected.phase)
    np.testing.assert_array_equal(actual.validation_estimated,
                                  expected.validation_estimated)
    np.testing.assert_array_equal(actual.validation_true,
                                  expected.validation_true)
    assert actual.accuracy == expected.accuracy


# ----------------------------------------------------------------------
# leakage and accuracy
# ----------------------------------------------------------------------

@pytest.mark.parametrize('gap, n_gap', [(0, 0), (0.005, 5)])
@pytest.mark.parametrize('neighbors', [None, 'hjorth'])
def test_nothing_from_the_gap_onward_is_used(gap, n_gap, neighbors):
    epochs = simulate_motor_epochs(20, sfreq=1000)
    pulse = 1600
    contaminated = epochs.copy()
    rng = np.random.default_rng(0)
    contaminated._data[..., pulse - n_gap:] = rng.normal(
        0, 1, contaminated._data[..., pulse - n_gap:].shape)
    nonfinite = epochs.copy()
    nonfinite._data[..., pulse - n_gap:] = np.nan

    kwargs = dict(neighbors=neighbors, gap=gap, features=ALL_FEATURES)
    expected, expected_result = add_phase_metadata(epochs, 'C3', **kwargs)
    assert np.isfinite(expected_result.accuracy)
    for replaced in (contaminated, nonfinite):
        actual, result = add_phase_metadata(replaced, 'C3', **kwargs)
        assert_same_result(result, expected_result)
        pd.testing.assert_frame_equal(actual.metadata, expected.metadata,
                                      check_exact=True)


def test_the_last_sample_before_the_gap_is_used():
    # the counterpart of the leakage test: the window is not cut too early
    epochs = simulate_epochs(5, sfreq=1000)
    _, expected = add_phase_metadata(epochs, 'C3', gap=0.005)
    epochs._data[..., 1600 - 6] += 50e-6
    _, actual = add_phase_metadata(epochs, 'C3', gap=0.005)
    assert np.all(actual.phase != expected.phase)


@pytest.mark.parametrize('gap', [0, 0.01, 0.08])
def test_known_phase_of_a_sine(gap):
    sfreq = 1000
    pulses = pulse_samples(30, sfreq)
    phases = 360 * 10 * np.arange(90 * sfreq) / sfreq % 360
    raw = make_raw(10 * np.cos(np.deg2rad(phases)), sfreq)
    # spread the pulses over the cycle
    pulses = pulses + np.arange(30) * 7

    _, result = add_phase_metadata(make_epochs(raw, pulses, tmin=-1.7), 'C3',
                                   gap=gap)

    # PHASTIMATE's Yule-Walker model damps the forecast of a perfect rhythm,
    # which costs a few degrees
    assert stats.mean_angular_error(result.phase, phases[pulses]) < 10
    assert result.accuracy > 0.94
    assert abs(result.mean_error) < 6


@pytest.mark.parametrize('sfreq', [250, 500, 1000, 2048, 5000])
def test_accuracy_does_not_depend_on_sampling_rate(sfreq):
    _, result = add_phase_metadata(simulate_epochs(120, sfreq), 'C3')
    assert result.accuracy > 0.8
    assert result.bin_accuracy > 0.5
    assert abs(result.mean_error) < 12
    assert result.estimator_params['ar_order'] == round(sfreq * 0.04)


def test_validation_accuracy_matches_accuracy_at_the_pulses():
    # without a pulse artifact the phase at the real pulses can be checked too
    epochs = simulate_epochs(120, sfreq=500, tmax=1.5)
    _, result = add_phase_metadata(epochs, 'C3')
    estimator = offline._build_phastimate((8, 13), 500)
    true = offline._ground_truth_phase(estimator, epochs.get_data()[:, 0])
    accuracy = 1 - stats.mean_angular_error(result.phase, true[:, 800]) / 180
    assert accuracy == pytest.approx(result.accuracy, abs=0.05)


def test_interpolated_pulse_needs_a_gap():
    sfreq = 1000
    clean = simulate_epochs(100, sfreq)
    artifact = clean.copy()
    times = artifact.times
    after = times >= 0
    artifact._data[..., after] += 100e-6 * np.exp(-times[after] / 0.03)
    start, stop = 1600 - 5, 1600 + 10
    ramp = np.linspace(0, 1, stop - start + 1)
    data = artifact._data
    data[..., start:stop + 1] = data[..., [start]] * (1 - ramp) + \
        data[..., [stop]] * ramp

    _, without_gap = add_phase_metadata(artifact, 'C3')
    _, with_gap = add_phase_metadata(artifact, 'C3', gap=0.005)
    _, reference = add_phase_metadata(clean, 'C3', gap=0.005)

    assert stats.resultant_vector_length(without_gap.phase) > 0.3
    # the interpolated segment starts at the original sample at -5 ms
    assert_same_result(with_gap, reference)
    assert stats.resultant_vector_length(with_gap.phase) < 0.25
    # validation is pulse-free, so it cannot reveal the difference
    assert without_gap.accuracy > 0.8


# ----------------------------------------------------------------------
# signal extraction
# ----------------------------------------------------------------------

@pytest.mark.parametrize('gap, sfreq, n_gap', [
    (0, 1000, 0),
    (0.005, 1000, 5),
    (0.0051, 1000, 6),
    (0.005, 500, 3),
    (0.007, 1000, 7),  # 0.007 * 1000 is 7.000000000000001
    (0.0001, 1000, 1),
])
def test_gap_is_rounded_up(gap, sfreq, n_gap):
    _, result = add_phase_metadata(simulate_epochs(3, sfreq), 'C3', gap=gap)
    assert result.gap == n_gap / sfreq


def test_batched_phases_match_estimate_phase(shared_epochs):
    epochs = shared_epochs
    _, result = add_phase_metadata(epochs, 'C3', gap=0.01)
    estimator = offline._build_phastimate((8, 13), 500)
    for phase, data in zip(result.phase, epochs.get_data()[:, 0] * 1e6):
        window = data[295:795]
        assert phase == pytest.approx(
            estimator.estimate_phase(window - window.mean(), horizon=5))


def test_power_is_in_microvolts_squared(shared_epochs, shared_result):
    metadata = shared_result[0].metadata
    estimator = offline._build_phastimate((8, 13), 500)
    windows = shared_epochs.get_data()[:, 0, 300:800] * 1e6
    expected = [estimator.check_power_threshold(window, return_power=True)
                for window in windows]
    np.testing.assert_allclose(metadata['power'], expected, rtol=1e-3)
    np.testing.assert_allclose(metadata['log_power'], np.log(expected),
                               atol=1e-3)


def test_power_of_a_sine_is_twice_its_variance():
    time = np.arange(20 * 500) / 500
    raw = make_raw(10 * np.sin(2 * np.pi * 10.5 * time), 500)
    epochs, _ = add_phase_metadata(make_epochs(raw, np.array([3000, 5000])),
                                   'C3', features=['power'])
    # an amplitude of 10 has a variance of 50 and an envelope power of 100
    np.testing.assert_allclose(epochs.metadata['power'], 100, rtol=0.05)


def test_amplifier_offset_does_not_change_phase(shared_epochs):
    shifted = shared_epochs.copy()
    shifted._data += 0.1  # 100 mV
    _, expected = add_phase_metadata(shared_epochs, 'C3')
    _, actual = add_phase_metadata(shifted, 'C3')
    np.testing.assert_allclose(
        stats.angular_error(actual.phase, expected.phase), 0, atol=0.01)
    assert actual.accuracy == pytest.approx(expected.accuracy, abs=1e-4)


def test_times_without_exactly_zero():
    sfreq = 1000
    data = simulate_rest(60, sfreq)
    pulses = pulse_samples(15, sfreq)
    epochs = make_epochs(make_raw(data, sfreq), pulses)

    def pulse_index(offset):
        times = epochs.times + offset / sfreq
        return offline._pre_pulse(epochs.get_data()[:, 0], times).shape[1]

    assert pulse_index(0) == 1600
    # the pulse is the sample within half a sample of time 0; on a tie the
    # earlier one, so no sample that may contain it is kept
    assert pulse_index(0.4) == 1600
    assert pulse_index(-0.4) == 1600
    assert pulse_index(-0.5) == 1600
    assert pulse_index(0.5) == 1599
    assert pulse_index(0.6) == 1599


def test_hjorth_uses_published_neighbours_when_available(shared_epochs):
    ch_names = ['FC5', 'FC3', 'FC1', 'C5', 'C3', 'C1', 'CP5', 'CP3', 'CP1']
    epochs = simulate_motor_epochs(8, ch_names=ch_names,
                                   montage='standard_1005')
    _, result = add_phase_metadata(epochs, 'C3', neighbors='hjorth')
    assert result.neighbors == HJORTH_NEIGHBORS['C3']

    # the same signal as the array function used in real time
    montage = np.array([hjorth_laplacian(epoch * 1e6, 'C3',
                                         ch_names=ch_names)
                        for epoch in epochs.get_data()])
    single = make_epochs(make_raw(np.zeros(20000), 500),
                         pulse_samples(8, 500))
    single._data = montage[:, np.newaxis] * 1e-6
    _, expected = add_phase_metadata(single, 'C3')
    np.testing.assert_allclose(result.phase, expected.phase)

    # without one of them, the nearest four are used
    _, result = add_phase_metadata(epochs.copy().drop_channels(['CP1']),
                                   'C3', neighbors='hjorth')
    assert set(result.neighbors) == {'FC3', 'CP3', 'C1', 'C5'}


def test_hjorth_nearest_neighbours_skip_bad_and_co_located_channels():
    montage = mne.channels.make_standard_montage('biosemi32')
    epochs = simulate_motor_epochs(3, ch_names=montage.ch_names,
                                   montage=montage)
    _, result = add_phase_metadata(epochs, 'Cz', neighbors='hjorth')
    first = result.neighbors
    assert len(first) == 4 and 'Cz' not in first

    epochs.info['bads'] = [first[0]]
    _, result = add_phase_metadata(epochs, 'Cz', neighbors='hjorth')
    assert first[0] not in result.neighbors
    assert set(first[1:]) < set(result.neighbors)

    # T3 and T7 are two names for one electrode in the 10-20 system
    ch_names = ['T7', 'T3', 'C5', 'FT7', 'TP7', 'C3', 'Cz']
    epochs = simulate_motor_epochs(3, ch_names=ch_names,
                                   montage='standard_1005')
    _, result = add_phase_metadata(epochs, 'T7', neighbors='hjorth')
    assert 'T3' not in result.neighbors


def test_published_neighbours_are_the_nearest_on_biosemi32():
    montage = mne.channels.make_standard_montage('biosemi32')
    names = [name for name in montage.ch_names if name != 'C3']
    epochs = simulate_motor_epochs(2, ch_names=['C3x', *names])
    positions = montage.get_positions()['ch_pos']
    positions['C3x'] = positions.pop('C3')
    epochs.set_montage(mne.channels.make_dig_montage(positions, coord_frame=(
        montage.get_positions()['coord_frame'])))
    _, result = add_phase_metadata(epochs, 'C3x', neighbors='hjorth')
    assert set(result.neighbors) == set(HJORTH_NEIGHBORS['C3'])


def test_missing_positions_raise():
    epochs = simulate_motor_epochs(3, ch_names=['Cz', 'C1', 'C2', 'FCz',
                                                'CPz'])
    with pytest.raises(ValueError, match=r'epochs\.set_montage'):
        add_phase_metadata(epochs, 'Cz', neighbors='hjorth')
    # an explicit list needs no positions
    _, result = add_phase_metadata(epochs, 'Cz', neighbors=['C1', 'C2'])
    assert result.neighbors == ('C1', 'C2')


# ----------------------------------------------------------------------
# metadata
# ----------------------------------------------------------------------

def test_features(shared_epochs, shared_result):
    epochs, result = shared_result
    metadata = epochs.metadata
    assert list(metadata) == [
        'phase', 'phase_cos', 'phase_sin', 'phase_bin', 'power', 'log_power',
        'phase_accuracy', 'phase_status']
    np.testing.assert_array_equal(metadata.index, shared_epochs.selection)
    np.testing.assert_array_equal(metadata['phase'], result.phase)
    assert np.all((result.phase >= 0) & (result.phase < 360))
    np.testing.assert_allclose(
        np.rad2deg(np.arctan2(metadata['phase_sin'],
                              metadata['phase_cos'])) % 360, result.phase)
    assert np.all(metadata['phase_accuracy'] == result.accuracy)
    assert np.all(metadata['phase_status'] == 'ok')

    selected = epochs["phase_bin == 'trough'"]
    assert 0 < len(selected) < len(epochs)
    assert selected.metadata['phase'].between(135, 225).all()


def test_phase_bins():
    phase = np.array([0, 44.9, 45, 90, 180, 270, 314.9, 315, 359.9, np.nan])

    def bins(n_bins):
        return offline._phase_bin(offline._Estimates(
            phase, phase, 0.9, n_bins))['phase_bin']

    assert bins(4)[:-1].tolist() == [
        'peak', 'peak', 'falling', 'falling', 'trough', 'rising', 'rising',
        'peak', 'peak']
    assert np.isnan(bins(4)[-1])
    np.testing.assert_array_equal(
        bins(8), [0, 45, 45, 90, 180, 270, 315, 315, 0, np.nan])


def test_default_columns_and_single_feature(shared_epochs):
    epochs, _ = add_phase_metadata(shared_epochs[:3], 'C3')
    assert list(epochs.metadata) == ['phase', 'phase_status']
    epochs, _ = add_phase_metadata(shared_epochs[:3], 'C3',
                                   features='log_power')
    assert list(epochs.metadata) == ['log_power', 'phase_status']


def test_failed_epochs_are_kept_with_a_reason():
    epochs = simulate_motor_epochs(12)
    epochs._data[2] = 0
    epochs._data[5, 0, 700] = np.nan
    epochs._data[7, 0] = 3e-5  # dead target channel, live neighbours
    epochs._data[9, 0, 10] = np.nan  # before the window: only validation

    with pytest.warns(UserWarning, match='3 of 12 epochs have no phase '
                                         r'\(2 flat, 1 nonfinite\)'):
        output, result = add_phase_metadata(
            epochs, 'C3', neighbors='hjorth', features=ALL_FEATURES)

    assert len(output) == 12
    assert result.status.tolist() == [
        'flat' if i in (2, 7) else 'nonfinite' if i == 5 else 'ok'
        for i in range(12)]
    failed = output.metadata[output.metadata['phase_status'] != 'ok']
    assert failed.drop(columns=['phase_status', 'phase_accuracy']) \
        .isna().all(axis=None)
    assert np.isfinite(result.phase[result.status == 'ok']).all()
    assert result.n_validation == 8
    assert np.isfinite(result.accuracy)
    assert len(output["phase_bin == 'peak'"]) <= 9


def test_rejected_epochs_keep_their_event_numbers(shared_epochs,
                                                  shared_result):
    dropped = shared_epochs.copy().drop([0, 3, 17])
    epochs, result = add_phase_metadata(dropped, 'C3')
    assert 3 not in epochs.metadata.index
    np.testing.assert_array_equal(result.selection, dropped.selection)
    np.testing.assert_array_equal(
        epochs.metadata['phase'],
        shared_result[0].metadata['phase'].loc[epochs.metadata.index])

    # epochs marked for rejection, but not dropped until the data is loaded
    data = simulate_rest(60, 500)
    pulses = pulse_samples(20, 500)
    data[pulses[4] + 10] += 1e4
    lazy = make_epochs(make_raw(data, 500), pulses, preload=False,
                       reject=dict(eeg=1e-3))
    epochs, result = add_phase_metadata(lazy, 'C3')
    assert 4 not in result.selection
    assert len(result.phase) == len(epochs) == 19

    # tables indexed by original event number join onto the metadata
    meps = pd.DataFrame({'mep': np.arange(20.)})
    joined = epochs.metadata.join(meps)
    np.testing.assert_array_equal(joined['mep'], epochs.selection)


def test_apply_to_with_different_rejections(shared_epochs, shared_result):
    source = shared_epochs.copy().drop([1, 5])
    clean = shared_epochs.copy().drop([5, 8, 9])
    before = clean.get_data().copy()

    with pytest.warns(UserWarning, match='1 no_source_epoch'):
        output, result = add_phase_metadata(source, 'C3', apply_to=clean)

    expected = shared_result[1].phase[clean.selection]
    expected[1] = np.nan  # event 1 was rejected from the source
    np.testing.assert_array_equal(result.phase, expected)
    np.testing.assert_array_equal(output.metadata['phase'], expected)
    np.testing.assert_array_equal(result.selection, clean.selection)
    assert output.metadata.loc[1, 'phase_status'] == 'no_source_epoch'
    np.testing.assert_array_equal(output.get_data(), before)
    assert clean.metadata is None and source.metadata is None


@pytest.mark.parametrize('how', ['decimate', 'resample', 'raw'])
def test_apply_to_with_another_sampling_rate(shared_epochs, shared_result,
                                             how):
    if how == 'raw':
        events = shared_epochs.events
        raw, events = make_raw(simulate_rest(110, 500), 500).resample(
            200, events=events, verbose=False)
        clean = make_epochs(raw, events[:, 0])
    elif how == 'decimate':
        # MNE leaves epochs.events in samples of the original recording
        clean = shared_epochs.copy().decimate(2, verbose=False)
    else:
        clean = shared_epochs.copy().resample(200)

    output, _ = add_phase_metadata(shared_epochs, 'C3', apply_to=clean)
    assert output.info['sfreq'] == clean.info['sfreq'] < 500
    np.testing.assert_array_equal(output.metadata['phase'],
                                  shared_result[1].phase)


def test_apply_to_must_match_events(shared_epochs):
    raw = make_raw(simulate_rest(110, 500), 500)
    shifted = make_epochs(raw, shared_epochs.events[:, 0] + 37)
    with pytest.raises(ValueError, match='40 of 40 shared events happen'):
        add_phase_metadata(shared_epochs, 'C3', apply_to=shifted)
    # rounding differences of one sample are allowed
    one_sample = make_epochs(raw, shared_epochs.events[:, 0] + 1)
    add_phase_metadata(shared_epochs, 'C3', apply_to=one_sample)

    with pytest.raises(ValueError, match='shares no events'):
        add_phase_metadata(shared_epochs[:5], 'C3',
                           apply_to=shared_epochs[5:])


def test_existing_metadata_and_input_are_preserved(shared_epochs):
    epochs = shared_epochs.copy()
    epochs.metadata = pd.DataFrame({'mep': np.arange(40.), 'phase': 'x'})
    before = epochs.metadata.copy()
    data = epochs.get_data().copy()

    with pytest.raises(ValueError, match='already has the columns phase. '
                                         'Use prefix'):
        add_phase_metadata(epochs, 'C3')
    output, result = add_phase_metadata(epochs, 'C3', overwrite=True)

    np.testing.assert_array_equal(output.metadata['mep'], before['mep'])
    np.testing.assert_array_equal(output.metadata['phase'], result.phase)
    pd.testing.assert_frame_equal(epochs.metadata, before)
    np.testing.assert_array_equal(epochs.get_data(), data)
    assert output is not epochs


def test_repeated_calls_with_prefixes():
    epochs = simulate_motor_epochs(10, ch_names=['C3', 'C4'])
    first, result_c3 = add_phase_metadata(epochs, 'C3', prefix='c3_')
    both, result_c4 = add_phase_metadata(first, 'C4', prefix='c4_')
    assert list(both.metadata) == ['c3_phase', 'c3_phase_status', 'c4_phase',
                                   'c4_phase_status']
    np.testing.assert_array_equal(both.metadata['c3_phase'], result_c3.phase)
    np.testing.assert_array_equal(both.metadata['c4_phase'], result_c4.phase)
    assert not np.array_equal(result_c3.phase, result_c4.phase)
    # phase_status takes the prefix too, so an unprefixed repeat clashes
    again, _ = add_phase_metadata(epochs, 'C3')
    with pytest.raises(ValueError, match='phase, phase_status'):
        add_phase_metadata(again, 'C4')


def test_metadata_survives_saving(shared_result, tmp_path):
    path = tmp_path / 'phase-epo.fif'
    shared_result[0].save(path, verbose=False)
    loaded = mne.read_epochs(path, verbose=False)
    np.testing.assert_allclose(loaded.metadata['phase'],
                               shared_result[1].phase)


# ----------------------------------------------------------------------
# validation and result
# ----------------------------------------------------------------------

def test_result_fields(shared_result):
    _, result = shared_result
    errors = stats.angular_error(result.validation_estimated,
                                 result.validation_true)
    assert result.n_validation == len(errors) == 40
    assert result.mean_angular_error == pytest.approx(np.abs(errors).mean())
    assert result.accuracy == pytest.approx(
        1 - result.mean_angular_error / 180)
    assert result.std_error == pytest.approx(stats.circular_std(errors))
    assert result.band == (8, 13)
    assert result.gap == 0
    assert result.neighbors is None
    params = result.estimator_params
    assert params['window_len'] == 1000
    assert params['window_edge'] == 60
    assert params['ar_order'] == 20
    assert len(params['real_time_filter']) == 125
    assert len(params['ground_truth_filter']) == 250
    with pytest.raises(AttributeError):
        result.accuracy = 1


def test_error_stats_keep_the_sign_of_the_bias():
    true = np.array([0., 90, 180, 270])
    errors = offline._error_stats((true - 9) % 360, true, 4)
    assert errors['mean_error'] == pytest.approx(-9)
    assert errors['std_error'] == pytest.approx(0, abs=1e-5)
    assert errors['accuracy'] == pytest.approx(0.95)
    assert errors['bin_accuracy'] == 1
    assert offline._error_stats((true + 50) % 360, true, 4)[
        'bin_accuracy'] == 0


def test_epochs_and_rest_validation_agree():
    data = simulate_rest(420, 500)
    raw = make_raw(data, 500)
    epochs = make_epochs(raw, pulse_samples(150, 500))
    _, from_epochs = add_phase_metadata(epochs, 'C3')
    _, from_rest = add_phase_metadata(epochs, 'C3', validation=raw)

    assert from_rest.n_validation > 200
    assert from_rest.accuracy == pytest.approx(from_epochs.accuracy,
                                               abs=0.04)
    np.testing.assert_array_equal(from_rest.phase, from_epochs.phase)

    _, repeat = add_phase_metadata(epochs, 'C3', validation=raw)
    assert_same_result(repeat, from_rest)
    _, other = add_phase_metadata(epochs, 'C3', validation=raw,
                                  random_state=1)
    assert other.accuracy != from_rest.accuracy


def test_rest_validation_uses_the_montage_of_the_epochs():
    ch_names = MOTOR
    data = np.array([simulate_rest(60, 500, seed) for seed in range(5)])
    epochs = make_epochs(make_raw(data, 500, ch_names),
                         pulse_samples(15, 500))
    # channels in another order, and one more
    order = [3, 0, 4, 2, 1]
    rest = make_raw(np.vstack([data[order], data[0]]), 500,
                    [ch_names[i] for i in order] + ['Cz'])
    laplacian = hjorth_laplacian(data, 'C3', ch_names=ch_names)
    single = make_epochs(make_raw(laplacian, 500), pulse_samples(15, 500))

    _, actual = add_phase_metadata(epochs, 'C3', neighbors='hjorth',
                                   validation=rest)
    _, expected = add_phase_metadata(single, 'C3',
                                     validation=make_raw(laplacian, 500))
    np.testing.assert_allclose(actual.validation_true,
                               expected.validation_true)
    with pytest.raises(ValueError, match='CP5 are not in the validation'):
        add_phase_metadata(epochs, 'C3', neighbors='hjorth',
                           validation=rest.copy().drop_channels(['CP5']))


# ----------------------------------------------------------------------
# warnings
# ----------------------------------------------------------------------

def messages_of(*args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        output = add_phase_metadata(*args, **kwargs)
    assert all(warning.filename == __file__ for warning in caught)
    return ' | '.join(str(warning.message) for warning in caught), output


def test_no_warnings_for_a_good_recording():
    messages, _ = messages_of(simulate_epochs(60), 'C3')
    assert messages == ''


def test_warns_about_low_accuracy(shared_epochs):
    # a much stronger rhythm of random phase starts at each pseudo-pulse, so
    # the data before it says nothing about its phase
    epochs = shared_epochs.copy()
    phase = np.random.default_rng(0).uniform(0, 2 * np.pi, (40, 1, 1))
    epochs._data[..., 550:] += 1e-3 * np.cos(
        2 * np.pi * 10 * epochs.times[550:] + phase)
    messages, (_, result) = messages_of(epochs, 'C3')
    assert result.accuracy < 0.6
    assert 'phase accuracy is low' in messages


def test_warns_about_few_pseudo_pulses(shared_epochs):
    messages, (_, result) = messages_of(shared_epochs[:29], 'C3')
    assert 'only 29 pseudo-pulses' in messages
    assert result.n_validation == 29
    assert 'imprecise' not in messages_of(shared_epochs[:30], 'C3')[0]


def test_warns_without_validation(shared_epochs):
    messages, (epochs, result) = messages_of(
        shared_epochs, 'C3', validation=None, features=ALL_FEATURES)
    assert 'validation is turned off' in messages
    assert np.isnan([result.accuracy, result.bin_accuracy, result.mean_error,
                     result.std_error, result.mean_angular_error]).all()
    assert result.n_validation == 0
    assert len(result.validation_true) == len(result.validation_estimated) \
        == 0
    assert epochs.metadata['phase_accuracy'].isna().all()
    assert np.isfinite(result.phase).all()


def test_short_epochs_are_estimated_but_not_validated(shared_epochs,
                                                      shared_result):
    short = shared_epochs.copy().crop(tmin=-1.0)
    messages, (_, result) = messages_of(short, 'C3')
    assert 'tmin <= -1.5, or pass rest EEG' in messages
    np.testing.assert_array_equal(result.phase, shared_result[1].phase)
    assert np.isnan(result.accuracy)

    # exactly enough data
    enough = shared_epochs.copy().crop(tmin=-1.5)
    assert messages_of(enough, 'C3')[1][1].n_validation == 40
    enough = shared_epochs.copy().crop(tmin=-1.51)
    messages, _ = messages_of(enough, 'C3', gap=0.006)
    assert 'tmin <= -1.512' in messages

    rest = make_raw(simulate_rest(2, 500)[:740], 500)
    messages, _ = messages_of(short, 'C3', validation=rest)
    assert 'rest EEG is too short' in messages


def test_warns_about_clustered_phases():
    epochs = simulate_epochs(60)
    # filtering across the pulse: what the module cannot undo
    epochs._data[..., 800:] += 1e-3
    leaked = epochs.copy().filter(1, 45, verbose=False)
    messages, (_, result) = messages_of(leaked, 'C3')
    assert 'clustered around' in messages
    assert stats.resultant_vector_length(result.phase) > 0.3
    # cutting first keeps the same artifact out
    assert 'clustered' not in messages_of(epochs, 'C3')[0]


def test_warns_about_narrow_band(shared_epochs):
    messages, _ = messages_of(shared_epochs, 'C3', band=(9, 11))
    assert 'phase and power reflect about 7.1-12.9 Hz' in messages


@pytest.mark.parametrize('sfreq', [250, 1000, 5000])
@pytest.mark.parametrize('band', [(8, 13), (13, 30), (4, 8)])
def test_standard_bands_can_be_resolved(band, sfreq):
    estimator = offline._build_phastimate(band, sfreq)
    assert offline._band_messages(estimator, band) == []


def test_warns_about_bad_channels():
    epochs = simulate_motor_epochs(4)
    epochs.info['bads'] = ['C3', 'CP1']
    assert 'C3, CP1 marked bad' in \
        messages_of(epochs, 'C3', neighbors='hjorth')[0]
    assert 'C3 marked bad' in messages_of(epochs, 'C3')[0]
    epochs.info['bads'] = ['FC1']
    assert 'FC1 marked bad' in \
        messages_of(epochs, 'C3', neighbors=['FC1', 'CP1'])[0]
    assert 'marked bad' not in messages_of(epochs, 'C3')[0]


def test_warns_about_one_sided_neighbours():
    montage = mne.channels.make_standard_montage('biosemi64')
    epochs = simulate_motor_epochs(2, ch_names=montage.ch_names,
                                   montage=montage)
    assert 'mostly on one side of it' in \
        messages_of(epochs, 'T7', neighbors='hjorth')[0]
    for channel in ('C3', 'Cz'):
        assert 'one side' not in \
            messages_of(epochs, channel, neighbors='hjorth')[0]


# ----------------------------------------------------------------------
# errors
# ----------------------------------------------------------------------

@pytest.mark.parametrize('kwargs, error, message', [
    ({'channel': 'Cz'}, ValueError, "'Cz' is not in the epochs"),
    ({'channel': 0}, TypeError, 'channel must be a str'),
    ({'neighbors': 'laplacian'}, ValueError, 'neighbors must be one of'),
    ({'neighbors': ['C5']}, ValueError, 'C5 are not in the epochs'),
    ({'neighbors': []}, ValueError, 'at least one channel'),
    ({'neighbors': ['C3']}, ValueError, 'cannot also be a neighbour'),
    ({'neighbors': [1]}, TypeError, 'channel names'),
    ({'band': (13, 8)}, ValueError, '0 < low < high'),
    ({'band': 10}, ValueError, 'band must be a 1D array'),
    ({'band': (8, 250)}, ValueError, 'half the sampling rate'),
    ({'band': (60, 90)}, ValueError, 'too high'),
    ({'features': ['phase', 'amplitude']}, ValueError, 'features must be'),
    ({'features': ['phase', 'phase']}, ValueError, 'duplicates'),
    ({'gap': -0.01}, ValueError, 'gap must be non-negative'),
    ({'n_bins': 1}, ValueError, 'n_bins must be at least 2'),
    ({'validation': 'rest'}, ValueError, 'validation must be one of'),
    ({'validation': 3}, TypeError, "validation must be 'epochs'"),
    ({'apply_to': 'clean'}, TypeError, 'apply_to must be an mne.Epochs'),
    ({'epochs': np.zeros(3)}, TypeError, 'epochs must be an mne.Epochs'),
    ({'prefix': None}, TypeError, 'prefix must be a str'),
    ({'overwrite': 1}, TypeError, 'overwrite must be a bool'),
    ({'random_state': -1}, ValueError, 'random_state must be at least 0'),
])
def test_argument_errors(shared_epochs, kwargs, error, message):
    with pytest.raises(error, match=message):
        add_phase_metadata(**{'epochs': shared_epochs, 'channel': 'C3',
                              **kwargs})


def test_too_little_data_before_the_pulse(shared_epochs):
    with pytest.raises(ValueError, match='tmin <= -1. Use tmin <= -1.5 to'):
        add_phase_metadata(shared_epochs.copy().crop(tmin=-0.9), 'C3')
    # one second is enough only without a gap
    with pytest.raises(ValueError, match='tmin <= -1.01. '):
        add_phase_metadata(shared_epochs.copy().crop(tmin=-1), 'C3',
                           gap=0.01)
    with pytest.raises(ValueError, match='tmin <= -2. Use tmin <= -3 to'):
        add_phase_metadata(shared_epochs, 'C3', band=(4, 8))


def test_pulse_must_be_reachable(shared_epochs):
    with pytest.raises(ValueError, match='no samples before time 0'):
        add_phase_metadata(shared_epochs.copy().crop(tmin=0), 'C3')
    with pytest.raises(ValueError, match='before the pulse at time 0'):
        add_phase_metadata(shared_epochs.copy().crop(tmax=-0.1), 'C3')


def test_epochs_may_end_just_before_the_pulse(shared_epochs, shared_result):
    cropped = shared_epochs.copy().crop(tmax=-1 / 500)
    _, result = add_phase_metadata(cropped, 'C3', apply_to=shared_epochs)
    np.testing.assert_array_equal(result.phase, shared_result[1].phase)


def test_sampling_rate_must_be_whole():
    epochs = simulate_epochs(6, sfreq=5000)
    epochs.decimate(3, verbose=False)
    with pytest.raises(ValueError, match='1666.67 Hz. It was decimated from '
                                         '5000 Hz by 3; decimate by 2 '):
        add_phase_metadata(epochs, 'C3')

    # an amplifier with a fractional rate: follow the advice in the error
    sfreq = 2441.40625
    data = simulate_rest(25, sfreq)
    native = make_epochs(make_raw(data, sfreq), pulse_samples(6, sfreq))
    with pytest.raises(ValueError, match='resample them to 2441 Hz'):
        add_phase_metadata(native, 'C3')
    before_pulse = native.copy().crop(tmax=-1 / sfreq).resample(2441)
    output, result = add_phase_metadata(before_pulse, 'C3', apply_to=native)
    assert output.info['sfreq'] == sfreq
    assert np.isfinite(result.phase).all()

    epochs = simulate_epochs(3)
    with pytest.raises(ValueError, match='Resample it to 333 Hz'):
        add_phase_metadata(epochs, 'C3', validation=make_raw(
            np.random.default_rng(0).normal(size=9000), 1000 / 3))


def test_rest_and_epochs_need_the_same_sampling_rate(shared_epochs):
    rest = make_raw(simulate_rest(20, 1000), 1000)
    with pytest.raises(ValueError, match='sampled at 1000 Hz but the epochs '
                                         'at 500 Hz'):
        add_phase_metadata(shared_epochs, 'C3', validation=rest)


# ----------------------------------------------------------------------
# optional dependencies
# ----------------------------------------------------------------------

@pytest.mark.parametrize('missing', ['mne', 'pandas'])
def test_import_without_optional_dependencies(missing):
    code = textwrap.dedent(f'''
        import sys
        sys.modules[{missing!r}] = None  # makes importing it fail
        import EEGPhasePy
        try:
            EEGPhasePy.offline.add_phase_metadata(None, 'C3')
        except ImportError as error:
            assert "pip install 'eegphasepy[mne]'" in str(error)
        else:
            raise AssertionError('no ImportError')
    ''')
    subprocess.run([sys.executable, '-c', code], check=True)


def test_import_does_not_load_optional_dependencies():
    code = ("import sys, EEGPhasePy; "
            "assert not {'mne', 'pandas'} & set(sys.modules)")
    subprocess.run([sys.executable, '-c', code], check=True)
