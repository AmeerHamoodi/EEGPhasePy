import abc
import hashlib
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import scipy.signal as signal
import matplotlib.figure

from .. import stats as circular
from ..ground_truth import _describe_filter
from ..utils.check import (
    _check_bool,
    _check_filter_coefficients,
    _check_int,
    _check_real_array,
    _check_real_number,
    _check_triggers,
)
from ..utils.filtering import _filtfilt
from ..viz import plot_polar_histogram, plot_topomap, plot_waveform_average

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    '''
    What an estimator's ``predict`` returns.

    Every estimator reports the phase it estimates at the current time (the
    sample after the window) and whether that phase is within the tolerance
    of the target. Estimators that predict *when* the target phase will
    occur, such as ETP, also report ``samples_until_target``.

    A ``PredictionResult`` is truthy when ``is_at_target`` is True, so
    ``if estimator.predict(window, 0):`` reads as "is the current phase at
    the target?" for every estimator.

    Attributes
    ----------
    phase : float
        Estimated phase at the current time, in degrees in [0, 360). 0 is a
        peak and 180 is a trough
    is_at_target : bool
        Whether ``phase`` is within ``tolerance`` degrees of the target
    samples_until_target : int | None
        Number of samples after the window until the target phase is
        predicted to occur, for estimators that predict the timing of the
        target (ETP). None for estimators that only estimate the current
        phase (PHASTIMATE, EPN)
    '''
    phase: float
    is_at_target: bool
    samples_until_target: Optional[int] = None

    def __bool__(self) -> bool:
        return self.is_at_target


def _phase_difference(phase: float, target_phase: float) -> float:
    '''
    Smallest absolute angle in degrees between two phases, handling the
    wrap at 360
    '''
    return abs((phase - target_phase + 180) % 360 - 180)


def _describe_param(value: Any) -> str:
    '''
    Compact representation of a parameter value for ``__repr__``
    '''
    if isinstance(value, np.ndarray):
        try:
            return _describe_filter(value)
        except (TypeError, ValueError, IndexError):
            return f'<array, shape {value.shape}>'
    return repr(value)


class Estimator(abc.ABC):
    '''
      Base model for all phase estimators. This class contains the helper
      functions, validation and base parameters needed for all estimators.

      ``Estimator`` is abstract. Every estimator implements the same
      interface, so estimators can be swapped for one another (for example
      in :func:`EEGPhasePy.simulation.simulate`):

      * ``fit(training_data, ...)`` trains or calibrates the estimator on
        resting-state data and returns it
      * ``estimate_phase(window)`` returns the phase in degrees at the
        current time
      * ``predict(window, target_phase, tolerance)`` returns a
        :class:`PredictionResult`

      ``get_params`` and ``set_params`` read and change the constructor
      parameters, so tuned estimators can be logged and reproduced.

      All estimators share one timing convention: the "current time" is the
      sample immediately after the last sample of the window passed in.
      Phases from ``estimate_phase`` and ``predict`` refer to that sample,
      and ``ETP.predict`` counts ``samples_to_wait`` from it. When simulating
      offline on a recording, a window ``data[start:start + n]`` therefore
      corresponds to a trigger at sample ``start + n``.

      All estimators also share one phase convention: degrees in
      [0, 360), where 0 is a peak and 180 is a trough. Target phases passed
      to ``predict``, ``phase_accuracy_from_triggers`` and
      ``compute_phase_stats`` are in degrees, and every method that returns
      a phase returns degrees in [0, 360) by default. Methods with a
      ``degree`` argument return radians in [0, :math:`2\\pi`) when it is
      False.

      ``real_time_filter`` and ``ground_truth_filter`` can be given as a 1D
      FIR numerator, a 2-row (numerator, denominator) array, or an
      (n_sections, 6) array of second-order sections (SOS), as returned by
      ``scipy.signal`` filter design functions with ``output='sos'``. SOS is
      recommended for IIR filters: high-order IIR filters in (numerator,
      denominator) form are numerically unstable and are rejected.
      ``ground_truth_filter`` can also be a callable that defines the ground
      truth some other way, such as
      :class:`~EEGPhasePy.ground_truth.EnsembleGroundTruth` (see
      :mod:`EEGPhasePy.ground_truth`).

      Parameters
      ----------
      real_time_filter
          Filter parameters for filter to apply for predicting phase.
          A 1D FIR numerator, a 2-row (numerator, denominator) array, or
          an (n_sections, 6) array of second-order sections. Use
          second-order sections for IIR filters
      ground_truth_filter
          Filter parameters for identifying "true" phase. See
          :cite:t:`Zrenner2020-zb` for an in-depth discussion
          on "true" phase. Same formats as ``real_time_filter``, or a
          callable ground truth (see :mod:`EEGPhasePy.ground_truth`)
      sampling_rate : int
          Original sampling rate of data. Integer-valued floats, such as
          MNE's ``raw.info['sfreq']``, are accepted.
      window_len : int
          Window length in ms. Optional parameter to specify window length
          to run pseudo-real-time simulations or to train `window_len`
          dependent models with. This should match whatever is used in
          real-time
      window_edge : int
          Window edge to remove in ms. Optional parameter to specify edge to
          remove after applying `real_time_filter`
    '''

    def __init__(self,
                 real_time_filter: npt.ArrayLike,
                 ground_truth_filter: npt.ArrayLike,
                 sampling_rate: int,
                 window_len: int = 500,
                 window_edge: int = 40) -> None:
        '''
        Base model for all phase estimators. This class contains the helper
        functions, validation and base parameters needed for all estimators.

        Parameters
        ----------
        real_time_filter
            Filter parameters for filter to apply for predicting phase.
            A 1D FIR numerator, a 2-row (numerator, denominator) array, or
            an (n_sections, 6) array of second-order sections. Use
            second-order sections for IIR filters
        ground_truth_filter
            Filter parameters for identifying "true" phase. See
            :cite:t:`Zrenner2020-zb` for an in-depth discussion
            on "true" phase. Same formats as ``real_time_filter``, or a
            callable ground truth (see :mod:`EEGPhasePy.ground_truth`)
        sampling_rate : int
            Original sampling rate of data. Integer-valued floats, such as
            MNE's ``raw.info['sfreq']``, are accepted.
        window_len : int
            Window length in ms. Optional parameter to specify window length
            to run pseudo-real-time simulations or to train `window_len`
            dependent models with. This should match whatever is used in
            real-time
        window_edge : int
            Window edge to remove in ms. Optional parameter to specify edge to
            remove after applying `real_time_filter`
        '''

        # checks the shape (FIR, (b, a) or SOS) and that IIR filters are
        # stable, so a bad filter fails here instead of returning NaN phases
        real_time_filter = _check_filter_coefficients(
            real_time_filter, 'real_time_filter')[0]
        if not callable(ground_truth_filter):
            ground_truth_filter = _check_filter_coefficients(
                ground_truth_filter, 'ground_truth_filter')[0]
        sampling_rate = _check_int(sampling_rate, 'sampling_rate',
                                   minimum=1, allow_integer_float=True)
        window_len = _check_int(window_len, 'window_len', minimum=1,
                                allow_integer_float=True)
        window_edge = _check_int(window_edge, 'window_edge', minimum=1,
                                 allow_integer_float=True)

        # validate edge not 0
        if int(sampling_rate * (window_edge / 1000)) == 0:
            raise ValueError(
                "window_edge is too small for the given sampling rate. " +
                "Please increase window_edge or decrease sampling_rate")

        # validate 2*edge does not exceed window length
        if int(sampling_rate * (window_edge / 1000)) * 2 >= \
                int(sampling_rate * (window_len / 1000)):
            raise ValueError(
                "window_edge is too large for the given window_len. " +
                "Please decrease window_edge or increase window_len")

        self.ground_truth_filter: Union[np.ndarray, Callable] = \
            ground_truth_filter
        self.sampling_rate: int = sampling_rate

        self.real_time_filter: np.ndarray = real_time_filter
        self.window_len: int = window_len
        self.window_edge: int = window_edge

        # (key, analytic signal) of the last ground-truth filtered recording
        self._ground_truth_cache = None

    # ------------------------------------------------------------------
    # shared interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def fit(self, training_data: npt.ArrayLike, *args, **kwargs) \
            -> 'Estimator':
        '''
        Train or calibrate the estimator on resting-state EEG

        Parameters
        ----------
        training_data : array_like (n_samples,)
            Unfiltered resting-state EEG from the target channel

        Returns
        -------
        self
        '''

    @abc.abstractmethod
    def estimate_phase(self, data: npt.ArrayLike) -> float:
        '''
        Estimate the phase at the current time, the sample immediately after
        the window

        Parameters
        ----------
        data : array_like (n_samples,)
            Window of unfiltered EEG data from the target channel

        Returns
        -------
        phase : float
            Estimated phase in degrees in [0, 360). 0 is a peak and 180 is a
            trough
        '''

    @abc.abstractmethod
    def predict(self, data: npt.ArrayLike, target_phase: Union[int, float],
                tolerance: Union[int, float] = 5) -> PredictionResult:
        '''
        Estimate the current phase and compare it with a target phase

        Parameters
        ----------
        data : array_like (n_samples,)
            Window of unfiltered EEG data from the target channel
        target_phase : int | float
            Target phase in degrees. 0 is a peak and 180 is a trough
        tolerance : int | float
            The current phase must be within ``tolerance`` degrees of
            ``target_phase`` for ``is_at_target`` to be True

        Returns
        -------
        prediction : PredictionResult
        '''

    def _prediction(self, phase: float, target_phase: Union[int, float],
                    tolerance: Union[int, float],
                    samples_until_target: Optional[int] = None) \
            -> PredictionResult:
        '''
        Build the :class:`PredictionResult` for an estimated phase
        '''
        return PredictionResult(
            phase=float(phase),
            is_at_target=bool(
                _phase_difference(phase, target_phase) <= tolerance),
            samples_until_target=samples_until_target)

    @staticmethod
    def _check_prediction_args(target_phase,
                               tolerance) -> Tuple[float, float]:
        return (_check_real_number(target_phase, 'target_phase'),
                _check_real_number(tolerance, 'tolerance',
                                   non_negative=True))

    def _check_window(self, data: npt.ArrayLike) -> np.ndarray:
        '''
        Validate a real-time window of raw EEG
        '''
        return _check_real_array(data, 'data', contents='samples',
                                 ndim=(1,)).astype(float, copy=False)

    def _ms_to_samples(self, ms: float) -> int:
        '''
        Convert milliseconds to samples, truncating like the rest of the
        estimator
        '''
        return int((ms / 1000) * self.sampling_rate)

    @classmethod
    def _get_param_names(cls) -> list:
        signature = inspect.signature(cls.__init__)
        return [name for name, parameter in signature.parameters.items()
                if name != 'self' and parameter.kind not in (
                    parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)]

    def get_params(self) -> Dict[str, Any]:
        '''
        Get the constructor parameters of this estimator.

        ``type(estimator)(**estimator.get_params())`` creates an unfitted
        estimator with the same settings, so the returned dict can be logged
        or saved to reproduce a tuned estimator. Parameters tuned after
        construction, such as those set by
        :py:meth:`~EEGPhasePy.estimators.PHASTIMATE.optimize_parameters`, are
        included.

        Returns
        -------
        params : dict
            Parameter names mapped to their current values
        '''
        return {name: getattr(self, name)
                for name in self._get_param_names()}

    def set_params(self, **params) -> 'Estimator':
        '''
        Set constructor parameters of this estimator.

        The new values are validated exactly as in the constructor, so an
        invalid combination raises and leaves the estimator unchanged.
        Fitted state (for example ETP's ``tadj`` or EPN's weights) is kept;
        call ``fit`` again if the change affects it.

        Parameters
        ----------
        **params
            Parameter names and their new values

        Returns
        -------
        self
        '''
        names = self._get_param_names()
        unknown = sorted(set(params) - set(names))
        if unknown:
            raise ValueError(
                f'Invalid parameter(s) {unknown} for '
                f'{type(self).__name__}. Valid parameters are {names}')

        validated = type(self)(**{**self.get_params(), **params})
        for name in params:
            setattr(self, name, getattr(validated, name))
        if 'ground_truth_filter' in params:
            self._ground_truth_cache = None
        return self

    def __repr__(self) -> str:
        params = ', '.join(f'{name}={_describe_param(value)}'
                           for name, value in self.get_params().items())
        return f'{type(self).__name__}({params})'

    # ------------------------------------------------------------------
    # filtering and ground truth
    # ------------------------------------------------------------------

    def _filter_data(self, dsp_filter: npt.ArrayLike,
                     data: npt.ArrayLike) -> np.ndarray:
        '''
        Forward/backward filters data using an FIR or IIR filter

        Parameters
        ----------
        dsp_filter : array_like (n_parameters) | array_like (2, n_parameters)
                     | array_like (n_sections, 6)
            Filter to apply to data: an FIR numerator, a (numerator,
            denominator) pair or second-order sections
        data : array (n_samples,)
            1D array representing window to filter

        Returns
        -------
        filtered_data : array (n_samples,)
            Data after filtering
        '''
        return _filtfilt(dsp_filter, data)

    def _ground_truth_analytic_signal(self,
                                      data: npt.ArrayLike) -> np.ndarray:
        '''
        Ground-truth filter `data` and return its analytic signal.

        The result for the most recent recording is cached, keyed on the
        contents of the data and of ``ground_truth_filter``, so computing
        several statistics or plots from the same recording filters it once.
        The returned array is read-only

        Parameters
        ----------
        data : array_like (n_samples,)
            Raw EEG data

        Returns
        -------
        analytic_signal : array (n_samples,)
            Hilbert transform of the ground-truth filtered data. Its real
            part is the filtered data and its angle is the phase in radians
        '''
        data = np.ascontiguousarray(data, dtype=float)
        ground_truth = self.ground_truth_filter

        digest = hashlib.blake2b(digest_size=16)
        digest.update(data)
        if callable(ground_truth):
            ground_truth_key = ('callable', id(ground_truth))
        else:
            gt_filter = np.ascontiguousarray(ground_truth, dtype=float)
            digest.update(gt_filter)
            ground_truth_key = gt_filter.shape
        key = (data.shape, ground_truth_key, digest.digest())

        cache = getattr(self, '_ground_truth_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1]

        if callable(ground_truth):
            analytic_signal = np.asarray(ground_truth(data))
            if analytic_signal.shape != data.shape:
                raise ValueError(
                    'ground_truth_filter returned an array of shape '
                    f'{analytic_signal.shape} for data of shape '
                    f'{data.shape}; it must return one value per sample')
            if not np.iscomplexobj(analytic_signal):
                analytic_signal = signal.hilbert(
                    _check_real_array(analytic_signal,
                                      'ground_truth_filter output'))
            analytic_signal = np.array(analytic_signal, dtype=complex)
        else:
            analytic_signal = signal.hilbert(
                self._filter_data(gt_filter, data))
        analytic_signal.setflags(write=False)
        self._ground_truth_cache = (key, analytic_signal)

        return analytic_signal

    def _ground_truth_margin(self) -> int:
        '''
        Number of samples at each end of a recording distorted by the ground
        truth's edge effects: the filter length, or a callable ground
        truth's ``margin`` attribute (0 if it has none)
        '''
        if callable(self.ground_truth_filter):
            margin = getattr(self.ground_truth_filter, 'margin', 0)
            return _check_int(margin, 'ground_truth_filter.margin',
                              minimum=0)
        _, numerator_length, denominator_length = \
            _check_filter_coefficients(
                self.ground_truth_filter, 'ground_truth_filter')
        return max(numerator_length, denominator_length)

    # ------------------------------------------------------------------
    # analysis of triggers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_phase(phase: np.ndarray, degree: bool,
                      full_circle: bool = True) -> np.ndarray:
        '''
        Convert phases in radians in [-pi, pi) to the requested units and
        range
        '''
        if degree:
            phase = np.rad2deg(phase)
        if full_circle:
            phase = phase % 360 if degree else phase % (2 * np.pi)
        return phase

    @staticmethod
    def _circular_stats(phase: np.ndarray,
                        degree: bool) -> tuple:
        '''
        Circular mean and standard deviation of phases given in radians.
        Both are nan when there are no phases
        '''
        mean = circular.circular_mean(phase, degree=False)
        std = circular.circular_std(phase, degree=False)
        if degree and len(phase) > 0:
            return float(np.rad2deg(mean) % 360), float(np.rad2deg(std))
        return mean, std

    @staticmethod
    def _accuracy(phase: np.ndarray, target_phase: float) -> float:
        '''
        Accuracy of phases in radians to a target phase in degrees. nan when
        there are no phases
        '''
        if len(phase) == 0:
            return np.nan

        target_phase_rad = np.deg2rad(target_phase)
        phase_errors = np.angle(np.exp(1j * (phase - target_phase_rad)))
        mean_abs_error_deg = np.mean(np.abs(np.rad2deg(phase_errors)))

        return float(1 - mean_abs_error_deg / 180)

    def check_power_threshold(self,
                              data: npt.ArrayLike,
                              power_threshold: Union[
                                  int, float, np.integer, np.floating, None
                              ] = None,
                              *,
                              return_power: bool = False) \
            -> Union[bool, float]:
        '''
        Check whether the current window has sufficient power in the
        real-time filter's frequency band, or return its measured power.

        Power is calculated by filtering the window, taking the Hilbert
        amplitude envelope, trimming the configured filter-edge samples from
        both ends and averaging the squared envelope. Input data must be
        expressed in microvolts. Thresholds and returned power are expressed
        in microvolts squared.

        Parameters
        ----------
        data : array_like (n_samples,)
            The unfiltered EEG data in the current window
        power_threshold : int | float | numpy.integer | numpy.floating | None
            Minimum mean-square Hilbert-envelope power in microvolts squared.
            Required unless ``return_power`` is True.
        return_power : bool
            If True, return the computed power instead of comparing it with
            ``power_threshold``. In this mode, ``power_threshold`` must be
            None.

        Returns
        -------
        result : bool | float
            The comparison result, or the computed power in microvolts squared
            when ``return_power`` is True
        '''
        return_power = _check_bool(return_power, 'return_power')
        if return_power:
            if power_threshold is not None:
                raise ValueError(
                    'power_threshold must be None when return_power is True')
        else:
            if power_threshold is None:
                raise ValueError(
                    'power_threshold is required when return_power is False')
            power_threshold = _check_real_number(
                power_threshold, 'power_threshold', non_negative=True)
        window = self._check_window(data)

        edge = self._ms_to_samples(self.window_edge)
        (_, numerator_length,
         denominator_length) = _check_filter_coefficients(
            self.real_time_filter)

        filter_length = max(numerator_length, denominator_length)
        pad_length = 3 * filter_length
        minimum_window_length = max(pad_length + 1, 2 * edge + 1)
        if len(window) < minimum_window_length:
            raise ValueError(
                'data window is too short: expected at least '
                f'{minimum_window_length} samples for filtering and edge '
                f'removal, got {len(window)}')

        try:
            filtered_data = self._filter_data(
                self.real_time_filter, window)
        except (TypeError, ValueError) as error:
            raise ValueError(
                'real_time_filter could not filter the data window: '
                f'{error}') from error

        analytic_signal = signal.hilbert(filtered_data)
        envelope = np.abs(analytic_signal)[edge:-edge]
        if not np.all(np.isfinite(envelope)):
            raise ValueError(
                'real_time_filter produced non-finite values for this window')
        with np.errstate(over='ignore', invalid='ignore'):
            power = np.mean(np.square(envelope))
        if not np.isfinite(power):
            raise ValueError(
                'computed power is non-finite; check the signal scale and '
                'filter coefficients')

        if return_power:
            return float(power)
        return bool(power >= power_threshold)

    def _check_recording(self, data: npt.ArrayLike,
                         triggers: npt.ArrayLike) -> Tuple[np.ndarray,
                                                           np.ndarray]:
        '''
        Validate a raw recording and the trigger samples within it
        '''
        data = _check_real_array(data, 'data', contents='samples',
                                 ndim=(1,))
        triggers = _check_triggers(triggers, len(data))
        return data, triggers

    def _trigger_phases(self, data: npt.ArrayLike,
                        triggers: npt.ArrayLike) -> np.ndarray:
        '''
        Ground-truth phase in radians in [-pi, pi) at each trigger
        '''
        data, triggers = self._check_recording(data, triggers)
        analytic_signal = self._ground_truth_analytic_signal(data)
        return np.angle(analytic_signal[triggers])

    def get_phase_from_triggers(self,
                                data: npt.ArrayLike,
                                triggers: npt.ArrayLike,
                                degree: bool = True,
                                full_circle: bool = True) -> np.ndarray:
        '''
        Get the ground-truth phase at each trigger sample

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data that the triggers correspond to.
            ``ground_truth_filter`` is applied by this method, so do not
            filter the data beforehand
        triggers : array_like (n_triggers)
            The sample number each trigger occurred at within the
            given EEG data. Must be whole numbers in the range
            [0, n_samples); negative indices are rejected
        degree=True : bool
            Whether to return the phase in degrees. If False, the phase is
            returned in radians
        full_circle=True : bool
            Whether to express phase values in full circle format (0 to 360
            or 0 to :math:`2\\pi`), matching the rest of the library, or in
            half circle format (-180 to 180 or :math:`-\\pi` to
            :math:`\\pi`)

        Returns
        -------
        phase_data : array (n_triggers)
            The phase each trigger in the `triggers` argument occurred at,
            in degrees in [0, 360) by default. 0 is a peak and 180 is a
            trough
        '''
        degree = _check_bool(degree, 'degree')
        full_circle = _check_bool(full_circle, 'full_circle')
        phase = self._trigger_phases(data, triggers)

        return self._format_phase(phase, degree, full_circle)

    def get_waveforms_from_triggers(self,
                                    data: npt.ArrayLike,
                                    triggers: npt.ArrayLike,
                                    tmin: Union[int, float],
                                    tmax: Union[int, float],
                                    *,
                                    return_dropped: bool = False) \
            -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        '''
        Get the corresponding ground-truth filtered waveform window for each
        trigger sample.

        Triggers whose window would extend past either end of the recording
        are dropped. When any are, a warning naming how many is logged
        through the ``EEGPhasePy.estimators.estimator`` logger; pass
        ``return_dropped=True`` to also get the dropped triggers.

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data that the triggers correspond to.
            ``ground_truth_filter`` is applied by this method, so do not
            filter the data beforehand
        triggers : array_like (n_triggers)
            The sample number each trigger occurred at within the given
            EEG data. Must be whole numbers in the range [0, n_samples)
        tmin : int | float
            The time in seconds before the trigger to include in the
            waveform window, as a positive number (e.g. 0.1 for 100 ms
            before the trigger). Unlike MNE's ``tmin``, this is not negative
        tmax : int | float
            The time in seconds after the trigger to include in the waveform
            window
        return_dropped : bool
            If True, also return the triggers that were dropped

        Returns
        -------
        waveform_data : array (n_waveforms, n_window_samples)
            One row per kept trigger, in trigger order. Each waveform is
            ``int(tmin * sampling_rate) + int(tmax * sampling_rate)``
            samples long
        dropped_triggers : array (n_dropped,)
            Only if ``return_dropped`` is True: the triggers whose window
            did not fit in the recording
        '''
        return_dropped = _check_bool(return_dropped, 'return_dropped')
        tmin = _check_real_number(tmin, 'tmin')
        tmax = _check_real_number(tmax, 'tmax')
        if tmin < 0:
            raise ValueError(
                f"tmin must be non-negative, got {tmin}. tmin is the time "
                "before the trigger as a positive number (e.g. tmin=0.1 for "
                "100 ms before the trigger), not MNE's negative tmin")
        if tmax < 0:
            raise ValueError(
                f"tmax must be non-negative, got {tmax}. tmax is the time "
                "after the trigger")

        fs = self.sampling_rate
        window_start_sample = int(tmin * fs)
        window_end_sample = int(tmax * fs)
        if window_start_sample + window_end_sample == 0:
            raise ValueError(
                "tmin and tmax are too small for the sampling rate: the "
                "waveform window would contain no samples")

        data, triggers = self._check_recording(data, triggers)
        filtered_data = self._ground_truth_analytic_signal(data).real

        starts = triggers - window_start_sample
        ends = triggers + window_end_sample
        kept = (starts >= 0) & (ends <= len(filtered_data))
        dropped = triggers[~kept]

        offsets = np.arange(-window_start_sample, window_end_sample)
        waveform_windows = filtered_data[triggers[kept, np.newaxis] + offsets]

        if len(dropped) > 0:
            logger.warning(
                "Dropped %d of %d triggers whose waveform window "
                "(%g s before to %g s after) extends past the recording "
                "(dropped samples: %s)", len(dropped), len(triggers), tmin,
                tmax, np.array2string(dropped, threshold=10))

        if return_dropped:
            return waveform_windows, dropped
        return waveform_windows

    def mean_phase_from_triggers(self,
                                 data: npt.ArrayLike,
                                 triggers: npt.ArrayLike,
                                 degree: bool = True) -> float:
        '''
        Get the circular mean for phase from trigger samples

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data array
        triggers : array_like (n_triggers)
            The samples at which triggers occurred
        degree : bool
            Optional. By default is True. Whether to return the mean in
            degrees (0 to 360) or radians (0 to :math:`2\\pi`)

        Returns
        -------
        circular_mean_phase : float
            The circular mean phase. nan if there are no triggers
        '''
        degree = _check_bool(degree, 'degree')
        phase = self._trigger_phases(data, triggers)

        return self._circular_stats(phase, degree)[0]

    def std_phase_from_triggers(self,
                                data: npt.ArrayLike,
                                triggers: npt.ArrayLike,
                                degree: bool = True) -> float:
        '''
        Get the circular standard deviation for phase from trigger samples.

        This is :math:`\\sqrt{-2 \\ln R}`, where :math:`R` is the mean
        resultant vector length (see
        :py:meth:`resultant_length_from_triggers`), as computed by
        ``scipy.stats.circstd``. It is close to the linear
        standard deviation when phases are concentrated, and grows without
        bound as :math:`R` approaches 0. Much of the phase-targeting
        literature reports :math:`R` (the phase-locking value) instead.

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data array
        triggers : array_like (n_triggers)
            The samples at which triggers occurred
        degree : bool
            Optional. By default is True. Whether to return the standard
            deviation in degrees or radians

        Returns
        -------
        phase_circular_std : float
            The phase data's circular standard deviation. nan if there are
            no triggers
        '''
        degree = _check_bool(degree, 'degree')
        phase = self._trigger_phases(data, triggers)

        return self._circular_stats(phase, degree)[1]

    def resultant_length_from_triggers(self,
                                       data: npt.ArrayLike,
                                       triggers: npt.ArrayLike) -> float:
        '''
        Get the mean resultant vector length :math:`R` of the phases at the
        trigger samples, also called the phase-locking value (PLV).

        :math:`R = |\\frac{1}{n} \\sum_k e^{i \\theta_k}|` ranges from 0
        (trigger phases spread evenly around the cycle) to 1 (every trigger
        at the same phase). See
        :func:`EEGPhasePy.stats.resultant_vector_length`

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data array
        triggers : array_like (n_triggers)
            The samples at which triggers occurred

        Returns
        -------
        R : float
            The resultant vector length. nan if there are no triggers
        '''
        phase = self._trigger_phases(data, triggers)
        return circular.resultant_vector_length(phase, degree=False)

    def phase_accuracy_from_triggers(self,
                                     data: npt.ArrayLike,
                                     triggers: npt.ArrayLike,
                                     target_phase: Union[int, float]) \
            -> float:
        '''
        Compute the accuracy of the triggers to the target phase. An accuracy
        of 50% means that the targeting is completely random. An accuracy
        below 50% means, the triggers tend to occur more often at the opposite
        phase.

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        ----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data array
        triggers : array_like (n_triggers)
            The array containing the samples trigger occurred at
        target_phase : int | float
            The phase to target given in degrees

        Returns
        -------
        accuracy : float
            The accuracy in decimal form. nan if there are no triggers, since
            accuracy is undefined without them (0 would mean "perfectly
            anti-phase")
        '''
        target_phase = _check_real_number(target_phase, 'target_phase')
        phase = self._trigger_phases(data, triggers)

        return self._accuracy(phase, target_phase)

    def compute_phase_stats(self,
                            data: npt.ArrayLike,
                            triggers: npt.ArrayLike,
                            target_phase: Optional[Union[int, float]] = None,
                            degree: bool = True,
                            *,
                            n_bootstrap: int = 0,
                            confidence: float = 0.95,
                            random_state: Optional[int] = None) -> dict:
        '''
        Compute the phase at each trigger and the circular statistics of
        those phases, filtering the data only once.

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        -----------
        data : array_like (n_samples)
            The raw (unfiltered) EEG data array
        triggers : array_like (n_triggers)
            The samples at which triggers occurred
        target_phase : None | int | float
            The phase that was targeted, in degrees. If None, accuracy and
            the V-test are not computed
        degree : bool
            Optional. By default is True. Whether to return phases, mean,
            standard deviation and confidence interval in degrees (0 to 360)
            or radians (0 to :math:`2\\pi`)
        n_bootstrap : int
            Number of bootstrap resamples for the confidence interval of the
            mean phase. 0 (default) skips it
        confidence : float
            Confidence level of the bootstrap interval
        random_state : int | None
            Seed for the bootstrap, for reproducible intervals

        Returns
        --------
        phase_stats : dict
            * ``'phase'``: array of the phase at each trigger
            * ``'n_triggers'``: the number of triggers
            * ``'mean'``: the circular mean
            * ``'std'``: the circular standard deviation,
              :math:`\\sqrt{-2 \\ln R}`
            * ``'resultant_length'``: the mean resultant vector length
              :math:`R` (phase-locking value)
            * ``'rayleigh'``: :class:`~EEGPhasePy.stats.RayleighResult`
              testing non-uniformity
            * ``'v_test'``: :class:`~EEGPhasePy.stats.VTestResult` testing
              concentration around ``target_phase`` (None without a target)
            * ``'accuracy'``: the accuracy to ``target_phase`` (None without
              a target)
            * ``'mean_ci'``: :class:`~EEGPhasePy.stats.ConfidenceInterval`
              of the mean phase (None if ``n_bootstrap`` is 0)

            Statistics are nan if there are no triggers
        '''
        degree = _check_bool(degree, 'degree')
        n_bootstrap = _check_int(n_bootstrap, 'n_bootstrap', minimum=0)
        if target_phase is not None:
            target_phase = _check_real_number(target_phase, 'target_phase')

        phase = self._trigger_phases(data, triggers)
        mean, std = self._circular_stats(phase, degree)
        accuracy = None if target_phase is None \
            else self._accuracy(phase, target_phase)
        v_test = None if target_phase is None \
            else circular.v_test(phase, np.deg2rad(target_phase),
                                 degree=False)
        mean_ci = None
        if n_bootstrap > 0:
            mean_ci = circular.bootstrap_mean_phase_ci(
                self._format_phase(phase, degree), confidence=confidence,
                n_bootstrap=n_bootstrap, degree=degree,
                random_state=random_state)

        return {
            'phase': self._format_phase(phase, degree),
            'n_triggers': len(phase),
            'mean': mean,
            'std': std,
            'resultant_length': circular.resultant_vector_length(
                phase, degree=False),
            'rayleigh': circular.rayleigh_test(phase, degree=False),
            'v_test': v_test,
            'accuracy': accuracy,
            'mean_ci': mean_ci,
        }

    def plot_mean_std_waveform_from_triggers(self,
                                             data: npt.ArrayLike,
                                             triggers: npt.ArrayLike,
                                             tmin: float,
                                             tmax: float) -> \
            matplotlib.figure.Figure:
        '''
        Plot mean waveform and standard deviation highlight from a set of
        triggers

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        -----------
        data : array_like (n_samples)
            The raw EEG data array
        triggers : array_like (n_samples)
            The samples at which triggers occurred
        tmin : float
            The time in seconds before the trigger to include in the waveform
            window, as a positive number (e.g. 0.1 for 100 ms before). Unlike
            MNE's ``tmin``, this is not negative
        tmax : float
            The time in seconds post-trigger to include in the waveform window

        Returns
        --------
        waveform_avg_plot: matplotlib.figure.Figure
            The pyplot figure of the average waveform
        '''
        fs = self.sampling_rate
        waveforms = self.get_waveforms_from_triggers(
            data, triggers, tmin, tmax)

        if len(waveforms) == 0:
            raise ValueError(
                "No waveforms could be extracted for the provided triggers " +
                "and time window")

        # t_trigger is the sample index (within each extracted segment) that
        # corresponds to t=0
        t_trigger = int(fs * tmin)

        return plot_waveform_average(waveforms, fs, t_trigger)

    def polar_histogram_from_triggers(self,
                                      data: npt.ArrayLike,
                                      triggers: npt.ArrayLike) -> \
            matplotlib.figure.Figure:
        '''
        Plot polar histogram from trigger samples and raw EEG data

        .. warning::
            The recording is filtered across the triggers. Use this only
            when the data around each trigger is free of pulse artifact and
            evoked responses, which would otherwise leak into the phase. For
            open-loop TMS-EEG use
            :func:`EEGPhasePy.offline.add_phase_metadata`

        Parameters
        -----------
        data : array_like (n_samples)
            The raw EEG data array
        triggers : array_like (n_samples)
            The samples at which triggers occurred

        Returns
        --------
        polar_histogram_figure : matplotlib.figure.Figure
            The pyplot figure of the polar histogram
        '''
        phase_data = self.get_phase_from_triggers(
            data, triggers, degree=False)

        return plot_polar_histogram(phase_data)

    def plot_topomap_from_triggers(self,
                                   data: npt.ArrayLike,
                                   triggers: npt.ArrayLike,
                                   positions: npt.ArrayLike) -> \
            matplotlib.figure.Figure:
        '''
        Plot the average voltage topography at trigger samples

        Parameters
        ----------
        data : array_like (n_channels, n_samples)
            The multichannel EEG data. Channels must be in the same order as
            the rows of ``positions``.
        triggers : array_like (n_triggers,)
            The sample indices at which triggers occurred
        positions : array_like (n_channels, 2)
            The 2D location of each channel

        Returns
        -------
        topomap_figure : matplotlib.figure.Figure
            The pyplot figure of the average voltage topography
        '''
        data = _check_real_array(data, 'data', contents='voltage samples',
                                 ndim=(2,))
        triggers = _check_real_array(
            triggers, 'triggers', contents='sample indices', ndim=(1,))

        if triggers.size == 0:
            raise ValueError('triggers must contain at least one sample index')
        if not np.all(triggers == np.floor(triggers)):
            raise ValueError('triggers must contain integer sample indices')
        if np.any(triggers < 0) or np.any(triggers >= data.shape[1]):
            raise ValueError('triggers contain sample indices outside data')

        trigger_indices = triggers.astype(np.intp)
        trigger_voltages = data[:, trigger_indices].T
        return plot_topomap(trigger_voltages, positions)
