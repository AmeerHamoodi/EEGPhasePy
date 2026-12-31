'''
Pre-pulse phase of every trial of an open-loop TMS-EEG study.

:func:`add_phase_metadata` estimates the phase at each pulse from the data
before it and adds it to the metadata of an :class:`mne.Epochs` object, along
with an estimate of how accurate those phases are. Data at or after the pulse
is removed before any filter runs, so the pulse artifact and the evoked
response cannot leak into the phase.

This module needs MNE and pandas: ``pip install 'eegphasepy[mne]'``.
'''
import math
import warnings
from dataclasses import dataclass
from types import ModuleType
from typing import (TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional,
                    Sequence, Tuple, Union)

import numpy as np
import scipy.signal as signal

from . import stats
from .estimators.phastimate import PHASTIMATE
from .spatial import HJORTH_NEIGHBORS, hjorth_weights, nearest_neighbors
from .utils.check import (
    _check_bool,
    _check_choice,
    _check_int,
    _check_real_array,
    _check_real_number,
)
from .utils.filtering import _filtfilt

if TYPE_CHECKING:
    import mne

#: Accuracy below which :func:`add_phase_metadata` warns. 0.5 is chance
LOW_ACCURACY = 0.60
#: Number of pseudo-pulses below which accuracy is reported as imprecise
MIN_VALIDATION = 30

# PHASTIMATE settings, in cycles of the band's low edge unless noted
_WINDOW_CYCLES = 8
_REAL_TIME_FILTER_CYCLES = 2
_GROUND_TRUTH_FILTER_CYCLES = 4
_WINDOW_EDGE = 60  # ms
_AR_SPAN = 0.04  # s: order 20 at 500 Hz

# largest ratio of the band the filter passes to the band requested
_MAX_BAND_RATIO = 1.5
# largest distance from the target to its neighbours' centroid, relative to
# the mean neighbour distance
_MAX_NEIGHBOR_OFFSET = 0.35
# seconds between pseudo-pulses in rest EEG, and the jitter added to each
_REST_INTERVAL = 2.0
_REST_JITTER = 1.0
# phases at the real pulses count as clustered beyond both of these
_CLUSTERED_PVALUE = 0.001
_CLUSTERED_LENGTH = 0.3

# windows filtered at once, which bounds the size of temporary arrays
_CHUNK = 128

_QUADRANTS = ('peak', 'falling', 'trough', 'rising')


@dataclass(frozen=True)
class PhaseMetadataResult:
    '''
    Phases and their estimated accuracy, from :func:`add_phase_metadata`

    Phases are in degrees in [0, 360), where 0 is a peak and 180 a trough.
    Without validation the accuracy and error values are nan, the
    ``validation_*`` arrays are empty and ``n_validation`` is 0.

    Attributes
    ----------
    phase : array (n_epochs,)
        Estimated phase at each pulse; ``phase[i]`` belongs to ``epochs[i]``
        of the returned epochs. nan if estimation failed
    selection : array (n_epochs,)
        Original event number of each entry (``epochs.selection``)
    status : array (n_epochs,)
        ``'ok'``, or why there is no phase: ``'flat'``, ``'nonfinite'`` or
        ``'no_source_epoch'``
    accuracy : float
        1 - mean angular error / 180 degrees. 0.5 is chance
    bin_accuracy : float
        Share of pseudo-pulses placed in the correct one of ``n_bins``
        phase bins. Chance is ``1 / n_bins``
    mean_error : float
        Bias: circular mean of the signed errors, in [-180, 180) degrees
    std_error : float
        Circular standard deviation of the signed errors, in degrees
    mean_angular_error : float
        Mean absolute error, from 0 to 180 degrees
    n_validation : int
        Number of pseudo-pulses the accuracy is based on
    validation_estimated : array (n_validation,)
        Estimated phase at each pseudo-pulse
    validation_true : array (n_validation,)
        Ground-truth phase at each pseudo-pulse
    band : tuple of float
        Frequency band in Hz
    gap : float
        Seconds excluded before each pulse, after rounding up to whole
        samples
    neighbors : tuple of str | None
        Channels whose mean was subtracted from the target channel
    estimator_params : dict
        ``get_params()`` of the PHASTIMATE instance that was used
    '''
    phase: np.ndarray
    selection: np.ndarray
    status: np.ndarray
    accuracy: float
    bin_accuracy: float
    mean_error: float
    std_error: float
    mean_angular_error: float
    n_validation: int
    validation_estimated: np.ndarray
    validation_true: np.ndarray
    band: Tuple[float, float]
    gap: float
    neighbors: Optional[Tuple[str, ...]]
    estimator_params: Dict[str, Any]


class _Estimates(NamedTuple):
    '''What the feature functions build their columns from'''
    phase: np.ndarray
    power: np.ndarray
    accuracy: float
    n_bins: int


def add_phase_metadata(epochs: 'mne.Epochs',
                       channel: str,
                       *,
                       neighbors: Union[None, str, Sequence[str]] = None,
                       band: Tuple[float, float] = (8, 13),
                       features: Sequence[str] = ('phase',),
                       gap: float = 0.0,
                       n_bins: int = 4,
                       validation: Union[None, str, 'mne.io.Raw'] = 'epochs',
                       apply_to: Optional['mne.Epochs'] = None,
                       prefix: str = '',
                       overwrite: bool = False,
                       random_state: Union[
                           int, np.random.Generator, None] = 0) \
        -> Tuple['mne.Epochs', PhaseMetadataResult]:
    '''
    Estimate the phase at each pulse of an open-loop TMS-EEG study and add it
    to the epochs' metadata.

    Everything at or after the pulse (time 0), and the ``gap`` before it, is
    removed before any filter runs. :class:`~EEGPhasePy.estimators.PHASTIMATE`
    then forecasts the phase at the pulse. Its accuracy is estimated by
    repeating this at pseudo-pulses placed where there was no stimulation.

    Epochs whose phase cannot be estimated are kept, with missing features and
    the reason in the ``phase_status`` column. Low accuracy raises a warning;
    whether to exclude a recording is left to you.

    Parameters
    ----------
    epochs : mne.Epochs
        Epochs with the pulse at time 0. Start them at least 1.6 s before the
        pulse (``tmin <= -1.6``) for the default band: 1.0 s plus ``gap`` is
        needed to estimate phase and 1.5 s plus twice ``gap`` to validate it.
        The continuous recording must **not** have been filtered, resampled
        or detrended across the pulses, which would spread the artifact into
        the pre-pulse data; this function cannot detect every such step.
        Never modified
    channel : str
        Name of the target EEG channel, e.g. ``'C3'``
    neighbors : None | "hjorth" | list of str
        Channels whose mean is subtracted from ``channel``. ``'hjorth'`` uses
        the published montage in :data:`EEGPhasePy.spatial.HJORTH_NEIGHBORS`
        if the recording has it, and otherwise the four nearest EEG channels
        that are not marked bad
    band : tuple of float
        Low and high edge of the frequency band in Hz. The settings were
        chosen for the alpha/mu band. Lower bands need longer epochs: 2 s to
        estimate and 3 s to validate for 4-8 Hz
    features : list of str
        Columns to add:

        * ``'phase'``: degrees in [0, 360), 0 is a peak and 180 a trough
        * ``'phase_sincos'``: ``phase_cos`` and ``phase_sin``, recommended
          for regression
        * ``'phase_bin'``: ``'peak'``, ``'falling'``, ``'trough'`` or
          ``'rising'``, centred on 0, 90, 180 and 270 degrees. If ``n_bins``
          is not 4, the centre of the bin in degrees
        * ``'power'``: band power before the pulse in µV², the mean squared
          Hilbert envelope (see
          :py:meth:`~EEGPhasePy.estimators.Estimator.check_power_threshold`).
          This is about twice the variance of the band-passed signal
        * ``'log_power'``: natural logarithm of ``power``
        * ``'phase_accuracy'``: the estimated accuracy of the recording,
          repeated on every row

        ``phase_status`` is always added: ``'ok'``, ``'flat'`` (the target
        channel or the montage signal is constant), ``'nonfinite'`` or
        ``'no_source_epoch'`` (an epoch of ``apply_to`` that is not in
        ``epochs``)
    gap : float
        Seconds to exclude just before the pulse, rounded up to whole samples.
        If the pulse was removed and interpolated, set ``gap`` to at least
        the length of the interpolated segment before the pulse:
        interpolated samples contain post-pulse signal. Validation cannot
        reveal this problem, because it uses pulse-free data
    n_bins : int
        Number of phase bins for ``'phase_bin'`` and ``bin_accuracy``
    validation : "epochs" | mne.io.Raw | None
        Where to place pseudo-pulses. ``'epochs'`` places one in the
        pre-pulse data of every epoch. A rest recording gets one every 2 s,
        with random jitter; it must contain no pulses and already be free of
        bad segments, because annotations are not inspected. None skips
        validation
    apply_to : mne.Epochs | None
        Other epochs of the same events, such as the fully cleaned ones, that
        receive the metadata instead of ``epochs``. Matched by
        ``epochs.selection``; never modified
    prefix : str
        Prepended to the name of every added column, including
        ``phase_status``. Use it to add a second channel or band
    overwrite : bool
        Whether to replace existing metadata columns of the same name. Other
        columns are always left as they are
    random_state : int | numpy.random.Generator | None
        Seed or generator for the jitter of pseudo-pulses in rest EEG

    Returns
    -------
    epochs : mne.Epochs
        Copy of ``epochs`` (or ``apply_to``) with the columns added to its
        metadata, which is indexed by original event number
    result : PhaseMetadataResult
        The phases, their estimated accuracy and the settings used

    Examples
    --------
    >>> epochs, result = add_phase_metadata(
    ...     epochs, channel='C3', neighbors='hjorth', gap=0.005,
    ...     features=['phase', 'phase_bin', 'log_power'])  # doctest: +SKIP
    >>> epochs["phase_bin == 'trough'"].average()  # doctest: +SKIP
    '''
    mne = _import_mne()

    # ---- arguments ----
    for value, name in ((epochs, 'epochs'), (apply_to, 'apply_to')):
        if not isinstance(value, mne.BaseEpochs) and \
                not (name == 'apply_to' and value is None):
            raise TypeError(f'{name} must be an mne.Epochs object, got '
                            f'{type(value).__name__}')
    if isinstance(validation, str):
        _check_choice(validation, 'validation', ('epochs',))
    elif validation is not None and \
            not isinstance(validation, mne.io.BaseRaw):
        raise TypeError("validation must be 'epochs', an mne Raw object of "
                        f'rest EEG or None, got {type(validation).__name__}')
    features = _check_features(features)
    gap = _check_real_number(gap, 'gap', non_negative=True)
    n_bins = _check_int(n_bins, 'n_bins', minimum=2)
    if not isinstance(prefix, str):
        raise TypeError('prefix must be a str')
    overwrite = _check_bool(overwrite, 'overwrite')
    if random_state is not None and \
            not isinstance(random_state, np.random.Generator):
        random_state = _check_int(random_state, 'random_state', minimum=0)

    messages: List[str] = []
    # rejects the epochs marked for dropping, so selection matches the data
    source = epochs.copy()
    source.drop_bad()
    if len(source) == 0:
        raise ValueError('epochs contains no epochs')
    sfreq = _check_sampling_rate(source, 'epochs')
    band = _check_band(band, sfreq)
    if validation is not None and not isinstance(validation, str):
        rest_sfreq = _check_sampling_rate(validation, 'validation')
        if rest_sfreq != sfreq:
            raise ValueError(
                f'the rest EEG is sampled at {rest_sfreq} Hz but the epochs '
                f'at {sfreq} Hz; resample the rest EEG to {sfreq} Hz')

    # ---- signal and estimator ----
    neighbors = _resolve_neighbors(source, channel, neighbors, messages)
    estimator = _build_phastimate(band, sfreq)
    messages += _band_messages(estimator, band)
    # rounding first absorbs floating-point error: 0.005 s at 1000 Hz is
    # exactly 5 samples
    n_gap = math.ceil(round(gap * sfreq, 6))

    target_signal, montage = _get_signal(source, channel, neighbors)
    target_signal = _pre_pulse(target_signal, source.times)
    montage = _pre_pulse(montage, source.times)
    n_pre = montage.shape[-1]
    n_window = estimator._ms_to_samples(estimator.window_len)
    n_truth = len(estimator.ground_truth_filter)
    n_estimate = n_window + n_gap
    n_validate = n_window + n_truth + 2 * n_gap
    if n_pre < n_estimate:
        raise ValueError(
            f'epochs have {n_pre / sfreq:.3f} s of data before the pulse, '
            f'but estimating {band[0]:g}-{band[1]:g} Hz phase needs one '
            f'window plus the gap: tmin <= {_tmin(n_estimate, sfreq)}. Use '
            f'tmin <= {_tmin(n_validate, sfreq)} to also estimate its '
            'accuracy from the epochs (at least 0.1 s more is recommended)')

    # ---- phase at the real pulses ----
    windows = _windows(montage, n_pre, n_window, n_gap)
    status = _window_status(
        windows, _windows(target_signal, n_pre, n_window, n_gap))
    phase, power = _estimate(estimator, windows, status, n_gap,
                             with_power=bool({'power', 'log_power'} &
                                             set(features)))

    # ---- accuracy at pseudo-pulses ----
    estimated = true = np.empty(0)
    problem = 'no pseudo-pulse had usable data, so accuracy is nan'
    if validation is None:
        problem = ('validation is turned off, so the accuracy of the phases '
                   'is unknown')
    elif isinstance(validation, str):
        if n_pre < n_validate:
            problem = (
                'the epochs are too short to estimate accuracy, which is '
                f'nan: start them at tmin <= {_tmin(n_validate, sfreq)}, or '
                'pass rest EEG as validation')
        else:
            estimated, true = _pseudo_pulses_from_epochs(
                target_signal, montage, status, estimator, n_gap)
    else:
        rest_target, rest_montage = _get_signal(validation, channel,
                                                neighbors)
        if len(rest_montage) < n_estimate + n_truth:
            problem = (
                'the rest EEG is too short to estimate accuracy, which is '
                f'nan: it lasts {len(rest_montage) / sfreq:.1f} s')
        else:
            estimated, true = _pseudo_pulses_from_raw(
                rest_target, rest_montage, estimator, n_gap,
                np.random.default_rng(random_state))
    errors = _error_stats(estimated, true, n_bins)
    messages += _accuracy_messages(errors) if len(true) > 0 else [problem]
    messages += _clustering_messages(phase[status == 'ok'])

    # ---- metadata ----
    if apply_to is None:
        output = source
        rows = np.arange(len(source))
    else:
        output = apply_to.copy()
        output.drop_bad()
        rows = _match_events(source, output)
    # rows is -1 for epochs without a source epoch
    matched = rows >= 0
    phase = np.where(matched, phase[rows], np.nan)
    power = np.where(matched, power[rows], np.nan)
    status = np.where(matched, status[rows], 'no_source_epoch')

    estimates = _Estimates(phase, power, errors['accuracy'], n_bins)
    columns = {}
    for feature in features:
        columns.update(_FEATURES[feature](estimates))
    columns['phase_status'] = status.astype(object)
    _merge_metadata(output, columns, prefix, overwrite)
    messages += _failure_messages(status)

    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)

    return output, PhaseMetadataResult(
        phase=phase,
        selection=np.array(output.selection),
        status=status,
        validation_estimated=estimated,
        validation_true=true,
        band=band,
        gap=n_gap / sfreq,
        neighbors=neighbors,
        estimator_params=estimator.get_params(),
        **errors)


# ----------------------------------------------------------------------
# arguments
# ----------------------------------------------------------------------

def _check_features(features: Sequence[str]) -> List[str]:
    if isinstance(features, str):
        features = [features]
    features = [_check_choice(feature, 'features', tuple(_FEATURES))
                for feature in features]
    if len(set(features)) != len(features):
        raise ValueError('features must not contain duplicates')
    return features


def _check_band(band: Tuple[float, float],
                sfreq: int) -> Tuple[float, float]:
    band = _check_real_array(band, 'band', contents='frequencies', ndim=(1,))
    if len(band) != 2 or not 0 < band[0] < band[1]:
        raise ValueError(
            'band must be a (low, high) pair of frequencies in Hz with '
            f'0 < low < high, got {tuple(band.tolist())}')
    if band[1] >= sfreq / 2:
        raise ValueError(
            f'band must end below half the sampling rate ({sfreq / 2:g} Hz), '
            f'got {band[1]:g} Hz')
    return float(band[0]), float(band[1])


# ----------------------------------------------------------------------
# MNE in
# ----------------------------------------------------------------------

def _import_mne() -> ModuleType:
    '''
    Import MNE, pointing to the ``mne`` extra if it or pandas is missing
    '''
    try:
        import mne
        import pandas  # noqa: F401  (epochs.metadata is a DataFrame)
    except ImportError as error:
        raise ImportError(
            'EEGPhasePy.offline requires the optional dependencies MNE and '
            "pandas. Install them with: pip install 'eegphasepy[mne]'"
        ) from error
    return mne


def _check_sampling_rate(inst: Any, name: str) -> int:
    '''
    Sampling rate as an int. Every window and filter length is a whole
    number of samples, so other rates are rejected
    '''
    sfreq = float(inst.info['sfreq'])
    if abs(sfreq - round(sfreq)) <= 1e-6 * sfreq:
        return round(sfreq)

    message = (f'the sampling rate of {name} must be a whole number, got '
               f'{sfreq:.6g} Hz. ')
    original = _event_rate(inst)
    if original != sfreq and original == round(original):
        # decimated by a factor that does not divide the original rate
        used = original / sfreq
        factor = min((k for k in range(1, 2 * math.ceil(used) + 1)
                      if original % k == 0), key=lambda k: abs(k - used))
        message += (f'It was decimated from {original:g} Hz by {used:g}; '
                    f'decimate by {factor} instead, which gives '
                    f'{original / factor:g} Hz')
    elif name == 'epochs':
        message += ('No decimation factor can fix this. Crop the epochs to '
                    'end just before the pulse, resample them to '
                    f'{round(sfreq)} Hz and pass the original epochs as '
                    'apply_to')
    else:
        message += f'Resample it to {round(sfreq)} Hz'
    raise ValueError(message)


def _event_rate(inst: Any) -> float:
    '''
    Sampling rate that ``inst.events`` counts in. MNE leaves the events alone
    when epochs are decimated or resampled, and keeps the original rate here
    '''
    return float(getattr(inst, '_raw_sfreq', None) or inst.info['sfreq'])


def _positions(inst: Any, names: Sequence[str]) -> np.ndarray:
    '''
    3D electrode positions (n_names, 3); nan where a channel has none
    '''
    positions = np.array([
        inst.info['chs'][inst.ch_names.index(name)]['loc'][:3]
        for name in names], dtype=float)
    positions[np.all(positions == 0, axis=1)] = np.nan
    return positions


def _hjorth_neighbors(inst: Any, channel: str) -> Tuple[str, ...]:
    '''
    The published neighbours of ``channel`` if the recording has them,
    otherwise the four nearest EEG channels that are not marked bad
    '''
    published = HJORTH_NEIGHBORS.get(channel, ())
    if published and set(published) <= set(inst.ch_names):
        return tuple(published)

    candidates = [name for name, kind in zip(inst.ch_names,
                                             inst.get_channel_types())
                  if kind == 'eeg' and name != channel and
                  name not in inst.info['bads']]
    names = [channel, *candidates]
    positions = _positions(inst, names)
    missing = [name for name, position in zip(names, positions)
               if not np.all(np.isfinite(position))]
    if missing:
        raise ValueError(
            f"neighbors='hjorth' needs the electrode positions of every EEG "
            f'channel, but {_join(missing)} have none. Add them with '
            'epochs.set_montage(...), or pass a list of neighbouring '
            'channels')
    return tuple(names[i] for i in nearest_neighbors(positions, 0))


def _resolve_neighbors(inst: Any, channel: str,
                       neighbors: Union[None, str, Sequence[str]],
                       messages: List[str]) -> Optional[Tuple[str, ...]]:
    '''
    Names of the neighbours to use. Appends a warning message for channels
    marked bad and for neighbours that lie to one side of the target
    '''
    if not isinstance(channel, str):
        raise TypeError('channel must be a str')
    if channel not in inst.ch_names:
        raise ValueError(f'channel {channel!r} is not in the epochs')

    if isinstance(neighbors, str):
        _check_choice(neighbors, 'neighbors', ('hjorth',))
        neighbors = _hjorth_neighbors(inst, channel)
    elif neighbors is not None:
        neighbors = tuple(neighbors)
        if not all(isinstance(name, str) for name in neighbors):
            raise TypeError('neighbors must be channel names')
        missing = [name for name in neighbors if name not in inst.ch_names]
        if missing:
            raise ValueError(f'neighbors {_join(missing)} are not in the '
                             'epochs')
        # rejects an empty list, duplicates and the target itself
        hjorth_weights(len(inst.ch_names), channel, neighbors, inst.ch_names)

    used = (channel, *(neighbors or ()))
    bads = [name for name in used if name in inst.info['bads']]
    if bads:
        messages.append(f'{_join(bads)} marked bad in info["bads"] but used '
                        'to estimate phase')

    if neighbors:
        positions = _positions(inst, used)
        distance = np.mean(np.linalg.norm(positions[1:] - positions[0],
                                          axis=1))
        offset = np.linalg.norm(positions[1:].mean(axis=0) - positions[0])
        # False when a position is unknown (nan)
        if offset > _MAX_NEIGHBOR_OFFSET * distance:
            messages.append(
                f'the neighbours of {channel} ({_join(neighbors)}) lie '
                'mostly on one side of it, so subtracting them does not '
                'isolate the activity under the electrode')
    return neighbors


def _get_signal(inst: Any, channel: str,
                neighbors: Optional[Sequence[str]]) \
        -> Tuple[np.ndarray, np.ndarray]:
    '''
    The target channel and the montage signal (target minus the mean of the
    neighbours) in microvolts, both (..., n_samples). They are the same
    without neighbours
    '''
    names = [channel, *(neighbors or ())]
    missing = [name for name in names if name not in inst.ch_names]
    if missing:
        raise ValueError(f'channels {_join(missing)} are not in the '
                         'validation recording')
    # picks in data order, so the result does not depend on whether MNE sorts
    picks = sorted(inst.ch_names.index(name) for name in names)
    data = inst.get_data(picks=picks) * 1e6  # volts to microvolts
    names = [inst.ch_names[pick] for pick in picks]
    target_signal = data[..., names.index(channel), :]
    if not neighbors:
        return target_signal, target_signal
    weights = hjorth_weights(len(names), channel, neighbors, names)
    return target_signal, np.tensordot(weights, data, axes=(0, -2))


def _pre_pulse(data: np.ndarray, times: np.ndarray) -> np.ndarray:
    '''
    Data before the pulse. The pulse is the first sample at or after time 0,
    or up to half a sample before it, since ``times`` may not contain 0
    '''
    sfreq = (len(times) - 1) / (times[-1] - times[0])
    pulse = math.ceil(round(-times[0] * sfreq - 0.5, 6))
    if pulse <= 0:
        raise ValueError(
            'epochs have no samples before time 0, the time of the pulse')
    if pulse > len(times):
        raise ValueError(
            f'epochs end at {times[-1]:.3f} s, before the pulse at time 0. '
            'Phase can only be estimated from data right up to the pulse')
    return data[:, :pulse]


# ----------------------------------------------------------------------
# estimation
# ----------------------------------------------------------------------

def _build_phastimate(band: Tuple[float, float], sfreq: int) -> PHASTIMATE:
    '''
    PHASTIMATE with lengths scaled to the band's low edge, and an AR order
    scaled to the sampling rate so that the model always spans 40 ms
    '''
    low = band[0]
    window_len = math.ceil(1000 * _WINDOW_CYCLES / low)
    if window_len <= 2 * _WINDOW_EDGE + 1000 * _AR_SPAN:
        raise ValueError(
            f'band {low:g}-{band[1]:g} Hz is too high: a window of '
            f'{_WINDOW_CYCLES} cycles is too short for the '
            f'{_WINDOW_EDGE} ms removed from both of its ends')
    real_time, ground_truth = (
        signal.firwin(round(cycles / low * sfreq), band, fs=sfreq,
                      pass_zero=False)
        for cycles in (_REAL_TIME_FILTER_CYCLES, _GROUND_TRUTH_FILTER_CYCLES))
    return PHASTIMATE(real_time, ground_truth, sfreq, window_len=window_len,
                      window_edge=_WINDOW_EDGE,
                      ar_order=max(1, round(_AR_SPAN * sfreq)))


def _band_messages(estimator: PHASTIMATE,
                   band: Tuple[float, float]) -> List[str]:
    '''
    Warn if the half-amplitude range of the two-pass real-time filter is much
    wider than the band
    '''
    frequencies, response = signal.freqz(
        estimator.real_time_filter, fs=estimator.sampling_rate,
        worN=np.linspace(0, min(4 * band[1], estimator.sampling_rate / 2),
                         4000))
    amplitude = np.abs(response) ** 2
    passed = frequencies[amplitude >= amplitude.max() / 2]
    if passed[-1] - passed[0] <= _MAX_BAND_RATIO * (band[1] - band[0]):
        return []
    return [f'band {band[0]:g}-{band[1]:g} Hz is narrower than the real-time '
            f'filter can resolve: phase and power reflect about '
            f'{passed[0]:.1f}-{passed[-1]:.1f} Hz']


def _windows(data: np.ndarray, target: Union[int, np.ndarray],
             n_window: int, n_gap: int) -> np.ndarray:
    '''
    The ``n_window`` samples ending ``n_gap`` samples before ``target``, one
    row per epoch (2D ``data``, one target) or per target (1D ``data``)
    '''
    if data.ndim == 2:
        return data[:, target - n_gap - n_window:target - n_gap]
    starts = np.asarray(target)[:, np.newaxis] - n_gap - n_window
    return data[starts + np.arange(n_window)]


def _window_status(windows: np.ndarray,
                   target_windows: np.ndarray) -> np.ndarray:
    '''
    ``'ok'``, ``'flat'`` or ``'nonfinite'`` for every window.

    The target channel is checked as well as the montage: with neighbours, a
    dead target channel still leaves a signal, but it is only theirs
    '''
    status = np.full(len(windows), 'ok', dtype=object)
    finite = np.isfinite(windows).all(axis=1) & \
        np.isfinite(target_windows).all(axis=1)
    for data in (windows, target_windows):
        # relative, because summing constant channels can round differently
        # from sample to sample
        data = data[finite]
        flat = np.ptp(data, axis=1) <= 1e-10 * np.abs(data).max(axis=1)
        status[np.flatnonzero(finite)[flat]] = 'flat'
    status[~finite] = 'nonfinite'
    return status


def _estimate(estimator: PHASTIMATE, windows: np.ndarray,
              status: np.ndarray, n_gap: int,
              with_power: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    '''
    Phase in degrees ``n_gap`` samples after each window's current time, and
    band power in the window if ``with_power``. nan where ``status`` is not
    ``'ok'``.

    Gives the phases of :py:meth:`PHASTIMATE.estimate_phase`, but filters
    many windows per call: SciPy's setup for the long filters used at high
    sampling rates takes far longer than filtering a window
    '''
    phase = np.full(len(windows), np.nan)
    power = np.full(len(windows), np.nan)
    edge = estimator._ms_to_samples(estimator.window_edge)
    usable = np.flatnonzero(status == 'ok')
    for start in range(0, len(usable), _CHUNK):
        rows = usable[start:start + _CHUNK]
        # DC-coupled amplifiers can have offsets thousands of times larger
        # than the rhythm, which the short filter does not fully remove
        chunk = windows[rows] - windows[rows].mean(axis=1, keepdims=True)
        filtered = estimator._filter_data(estimator.real_time_filter, chunk)
        phase[rows] = _to_degrees(estimator._estimate_phases(
            filtered, edge, estimator.ar_order, horizon=n_gap))
        if with_power:
            power[rows] = [
                estimator.check_power_threshold(window, return_power=True)
                for window in chunk]
    return phase, power


def _to_degrees(radians: np.ndarray) -> np.ndarray:
    '''
    Degrees in [0, 360)
    '''
    degrees = np.rad2deg(radians) % 360
    # the modulo of a tiny negative angle rounds up to 360
    return np.where(degrees >= 360, 0, degrees)


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------

def _ground_truth_phase(estimator: PHASTIMATE,
                        data: np.ndarray) -> np.ndarray:
    '''
    Zero-phase filtered phase in degrees in [0, 360) at every sample
    '''
    dsp_filter = estimator.ground_truth_filter
    # SciPy's default padding can exceed the data before a pulse
    padlen = min(3 * len(dsp_filter), data.shape[-1] - 1)
    data = data - data.mean(axis=-1, keepdims=True)
    analytic_signal = signal.hilbert(
        _filtfilt(dsp_filter, data, padlen=padlen), axis=-1)
    return _to_degrees(np.angle(analytic_signal))


def _pseudo_pulses_from_epochs(target_signal: np.ndarray,
                               montage: np.ndarray, status: np.ndarray,
                               estimator: PHASTIMATE, n_gap: int) \
        -> Tuple[np.ndarray, np.ndarray]:
    '''
    Estimated and true phase at one pseudo-pulse per usable epoch, placed so
    that the ground-truth filter ends where the real pulse's gap starts
    '''
    n_window = estimator._ms_to_samples(estimator.window_len)
    end = montage.shape[-1] - n_gap
    pseudo_pulse = end - len(estimator.ground_truth_filter)

    windows = _windows(montage, pseudo_pulse, n_window, n_gap)
    usable = (_window_status(windows, _windows(
        target_signal, pseudo_pulse, n_window, n_gap)) == 'ok') & \
        (status == 'ok') & np.isfinite(montage[:, :end]).all(axis=1)
    if not usable.any():
        return np.empty(0), np.empty(0)

    estimated, _ = _estimate(estimator, windows[usable], status[usable],
                             n_gap)
    true = _ground_truth_phase(estimator, montage[usable, :end])
    return estimated, true[:, pseudo_pulse]


def _pseudo_pulses_from_raw(target_signal: np.ndarray, montage: np.ndarray,
                            estimator: PHASTIMATE, n_gap: int,
                            rng: np.random.Generator) \
        -> Tuple[np.ndarray, np.ndarray]:
    '''
    Estimated and true phase at pseudo-pulses every 2 s of rest EEG, each
    delayed by a random jitter so they cannot lock to a rhythm
    '''
    if not np.isfinite(montage).all():
        raise ValueError('the rest EEG must contain only finite samples')
    fs = estimator.sampling_rate
    n_window = estimator._ms_to_samples(estimator.window_len)
    first = n_window + n_gap
    last = len(montage) - len(estimator.ground_truth_filter)
    pulses = np.arange(first, last + 1, round(_REST_INTERVAL * fs))
    pulses = pulses + rng.integers(0, round(_REST_JITTER * fs), len(pulses),
                                   endpoint=True)
    # keep at least one pseudo-pulse in a recording that only just fits one
    pulses = np.minimum(pulses, last)

    windows = _windows(montage, pulses, n_window, n_gap)
    status = _window_status(windows, _windows(target_signal, pulses,
                                              n_window, n_gap))
    usable = status == 'ok'
    estimated, _ = _estimate(estimator, windows[usable], status[usable],
                             n_gap)
    true = _ground_truth_phase(estimator, montage)
    return estimated, true[pulses[usable]]


def _error_stats(estimated: np.ndarray, true: np.ndarray,
                 n_bins: int) -> Dict[str, Any]:
    '''
    The accuracy and error fields of :class:`PhaseMetadataResult`
    '''
    if len(true) == 0:
        return dict(accuracy=np.nan, bin_accuracy=np.nan, mean_error=np.nan,
                    std_error=np.nan, mean_angular_error=np.nan,
                    n_validation=0)
    errors = stats.angular_error(estimated, true)
    mean_angular_error = stats.mean_angular_error(estimated, true)
    # circular_mean returns [0, 360): a -9 degree bias would read as 351
    mean_error = stats.angular_error([stats.circular_mean(errors)], [0])[0]
    return dict(
        accuracy=1 - mean_angular_error / 180,
        bin_accuracy=float(np.mean(_bin_index(estimated, n_bins) ==
                                   _bin_index(true, n_bins))),
        mean_error=float(mean_error),
        std_error=stats.circular_std(errors),
        mean_angular_error=mean_angular_error,
        n_validation=len(true))


# ----------------------------------------------------------------------
# warnings
# ----------------------------------------------------------------------

def _accuracy_messages(errors: Dict[str, Any]) -> List[str]:
    messages = []
    if errors['accuracy'] < LOW_ACCURACY:
        messages.append(
            f'phase accuracy is low: {errors["accuracy"]:.0%}, where 50% is '
            'chance. Phase-dependent effects may be impossible to detect in '
            'this recording')
    if errors['n_validation'] < MIN_VALIDATION:
        messages.append(
            f'accuracy is imprecise: it is based on only '
            f'{errors["n_validation"]} pseudo-pulses')
    return messages


def _clustering_messages(phase: np.ndarray) -> List[str]:
    length = stats.resultant_vector_length(phase)
    if not (length > _CLUSTERED_LENGTH and
            stats.rayleigh_test(phase).pvalue < _CLUSTERED_PVALUE):
        return []
    return [f'phases at the pulses are clustered around '
            f'{stats.circular_mean(phase):.0f} degrees (resultant length '
            f'{length:.2f}). Unless the pulses were timed to the rhythm, '
            'pulse artifact may have leaked into the pre-pulse data: check '
            'that nothing was filtered across the pulse and that gap covers '
            'any interpolated samples']


def _failure_messages(status: np.ndarray) -> List[str]:
    reasons, counts = np.unique(status[status != 'ok'].astype(str),
                                return_counts=True)
    if len(reasons) == 0:
        return []
    detail = ', '.join(f'{count} {reason}'
                       for reason, count in zip(reasons, counts))
    return [f'{counts.sum()} of {len(status)} epochs have no phase '
            f'({detail}); see the phase_status column']


def _tmin(n_samples: int, sfreq: int) -> str:
    '''
    ``tmin`` that gives ``n_samples`` before the pulse, rounded away from it
    '''
    return f'{-math.ceil(round(1000 * n_samples / sfreq, 6)) / 1000:g}'


def _join(names: Sequence[str]) -> str:
    return ', '.join(names)


# ----------------------------------------------------------------------
# features: each function returns {column name: array}
# ----------------------------------------------------------------------

def _bin_index(phase: np.ndarray, n_bins: int) -> np.ndarray:
    '''
    Index of the bin each phase falls in; bin ``i`` is centred on
    ``i * 360 / n_bins`` degrees
    '''
    return np.floor(phase / (360 / n_bins) + 0.5) % n_bins


def _phase(estimates: _Estimates) -> Dict[str, np.ndarray]:
    return {'phase': estimates.phase}


def _phase_sincos(estimates: _Estimates) -> Dict[str, np.ndarray]:
    radians = np.deg2rad(estimates.phase)
    return {'phase_cos': np.cos(radians), 'phase_sin': np.sin(radians)}


def _phase_bin(estimates: _Estimates) -> Dict[str, np.ndarray]:
    index = _bin_index(estimates.phase, estimates.n_bins)
    if estimates.n_bins != len(_QUADRANTS):
        return {'phase_bin': index * 360 / estimates.n_bins}
    return {'phase_bin': np.array(
        [np.nan if np.isnan(i) else _QUADRANTS[int(i)] for i in index],
        dtype=object)}


def _power(estimates: _Estimates) -> Dict[str, np.ndarray]:
    return {'power': estimates.power}


def _log_power(estimates: _Estimates) -> Dict[str, np.ndarray]:
    return {'log_power': np.log(estimates.power)}


def _phase_accuracy(estimates: _Estimates) -> Dict[str, np.ndarray]:
    return {'phase_accuracy': np.full(len(estimates.phase),
                                      estimates.accuracy)}


_FEATURES = {
    'phase': _phase,
    'phase_sincos': _phase_sincos,
    'phase_bin': _phase_bin,
    'power': _power,
    'log_power': _log_power,
    'phase_accuracy': _phase_accuracy,
}


# ----------------------------------------------------------------------
# MNE out
# ----------------------------------------------------------------------

def _match_events(source: Any, target: Any) -> np.ndarray:
    '''
    Row of ``source`` with the same ``selection`` as each epoch of
    ``target``, or -1. Raises unless the matched events happened at the same
    time, to within one sample at the lower sampling rate
    '''
    for inst in (source, target):
        if len(np.unique(inst.selection)) != len(inst.selection):
            raise ValueError('apply_to can only be matched to epochs whose '
                             'selection has no repeated event numbers')
    row = {number: i for i, number in enumerate(source.selection)}
    rows = np.array([row.get(number, -1) for number in target.selection],
                    dtype=int)
    matched = rows >= 0
    if not matched.any():
        raise ValueError('apply_to shares no events with epochs: no '
                         'selection value is present in both')

    source_times = source.events[rows[matched], 0] / _event_rate(source)
    target_times = target.events[matched, 0] / _event_rate(target)
    tolerance = 1 / min(source.info['sfreq'], target.info['sfreq'])
    differs = np.abs(source_times - target_times) > tolerance * (1 + 1e-6)
    if differs.any():
        first = np.flatnonzero(differs)[0]
        raise ValueError(
            f'apply_to does not match the events of epochs: {differs.sum()} '
            f'of {matched.sum()} shared events happen at different times. '
            f'Event {target.selection[matched][first]} is at '
            f'{source_times[first]:.4f} s in epochs and '
            f'{target_times[first]:.4f} s in apply_to')
    return rows


def _merge_metadata(epochs: Any, columns: Dict[str, np.ndarray],
                    prefix: str, overwrite: bool) -> None:
    '''
    Add ``columns`` to the metadata of ``epochs`` in place
    '''
    import mne
    import pandas as pd

    columns = {prefix + name: values for name, values in columns.items()}
    if epochs.metadata is None:
        metadata = pd.DataFrame(index=epochs.selection)
    else:
        metadata = epochs.metadata.copy()
    existing = [name for name in columns if name in metadata.columns]
    if existing and not overwrite:
        raise ValueError(
            f'the metadata already has the columns {_join(existing)}. Use '
            'prefix to add these under another name, or overwrite=True to '
            'replace them')
    for name, values in columns.items():
        metadata[name] = values
    with mne.use_log_level('warning'):
        epochs.metadata = metadata
