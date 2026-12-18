'''
Alternative ground-truth definitions.

The "true" phase of an EEG oscillation is not uniquely defined: it depends
on the filter used to isolate the oscillation :cite:p:`Zrenner2020-zb`. By
default an estimator's ground truth is a single zero-phase
``ground_truth_filter`` followed by a Hilbert transform. Instead of filter
coefficients, ``ground_truth_filter`` can also be a callable that maps raw
data to the ground-truth signal, such as :class:`EnsembleGroundTruth`, which
combines several filters into one ground truth.

A ground-truth callable takes the raw (n_samples,) recording and returns
either the ground-truth filtered signal (real, (n_samples,)) or its analytic
signal (complex, (n_samples,)). A real result is Hilbert transformed. It may
define a ``margin`` attribute: the number of samples at each end of the
recording that are distorted by edge effects, which ``EPN.fit`` skips when
building training targets. Without it, no samples are skipped.
'''
from typing import Optional, Sequence

import numpy as np
import numpy.typing as npt
import scipy.signal as signal

from .utils.check import (
    _check_filter_coefficients,
    _check_real_array,
    _filter_form,
)
from .utils.filtering import _filtfilt


def _describe_filter(coefficients: np.ndarray) -> str:
    '''
    Short description of a validated filter, e.g. ``<FIR, 128 taps>``
    '''
    form = _filter_form(coefficients)
    if form == 'fir':
        return f'<FIR, {len(coefficients)} taps>'
    if form == 'ba':
        return f'<IIR (b, a), order {len(coefficients[1]) - 1}>'
    return f'<IIR SOS, {len(coefficients)} sections>'


class EnsembleGroundTruth:
    '''
    Ground truth defined by an ensemble of filters.

    Each filter is applied forwards and backwards (zero phase) to the raw
    data and Hilbert transformed. The ensemble's analytic signal is the
    (optionally weighted) mean of the individual analytic signals, so its
    phase is the amplitude-weighted circular mean of the filters' phases and
    its real part is the mean filtered signal. Averaging over filters that
    differ in order, band edges or design makes the ground truth less
    dependent on any single filter choice, as suggested by
    :cite:t:`Zrenner2020-zb`.

    Pass an instance as ``ground_truth_filter`` to any estimator.

    Parameters
    ----------
    filters : sequence of array_like
        The filters to combine. Each is a 1D FIR numerator, a 2-row
        (numerator, denominator) array or an (n_sections, 6) array of
        second-order sections. Must be a list or tuple, so that it cannot be
        confused with a single (numerator, denominator) filter
    weights : array_like (n_filters,) | None
        Non-negative weight of each filter. None (default) weights every
        filter equally

    Examples
    --------
    >>> import scipy.signal as signal
    >>> fs = 500
    >>> ground_truth = EnsembleGroundTruth([
    ...     signal.firwin(order, band, fs=fs, pass_zero=False)
    ...     for order in (250, 500) for band in ([8, 12], [7, 13])])
    '''

    def __init__(self, filters: Sequence[npt.ArrayLike],
                 weights: Optional[npt.ArrayLike] = None) -> None:
        if not isinstance(filters, (list, tuple)):
            raise TypeError(
                'filters must be a list or tuple of filters, so that it '
                'cannot be confused with a single (numerator, denominator) '
                'filter')
        if len(filters) == 0:
            raise ValueError('filters must contain at least one filter')

        self.filters = []
        self._margin = 0
        for i, dsp_filter in enumerate(filters):
            coefficients, numerator_length, denominator_length = \
                _check_filter_coefficients(dsp_filter, f'filters[{i}]')
            self.filters.append(coefficients)
            self._margin = max(self._margin, numerator_length,
                               denominator_length)

        if weights is None:
            self.weights = np.full(len(self.filters), 1 / len(self.filters))
        else:
            weights = _check_real_array(weights, 'weights', ndim=(1,))
            if len(weights) != len(self.filters):
                raise ValueError(
                    f'weights must have one value per filter, got '
                    f'{len(weights)} weights for {len(self.filters)} '
                    'filters')
            if np.any(weights < 0) or weights.sum() == 0:
                raise ValueError(
                    'weights must be non-negative and not all zero')
            self.weights = weights / weights.sum()

    @property
    def margin(self) -> int:
        '''
        Length of the longest filter, in samples: the number of samples at
        each end of a recording that are distorted by edge effects
        '''
        return self._margin

    def __call__(self, data: npt.ArrayLike) -> np.ndarray:
        '''
        Analytic signal of the ensemble ground truth

        Parameters
        ----------
        data : array_like (n_samples,)
            Raw EEG data

        Returns
        -------
        analytic_signal : array (n_samples,)
            Weighted mean of each filter's analytic signal
        '''
        data = np.asarray(data, dtype=float)
        analytic_signal = np.zeros(data.shape, dtype=complex)
        for weight, coefficients in zip(self.weights, self.filters):
            analytic_signal += weight * signal.hilbert(
                _filtfilt(coefficients, data))
        return analytic_signal

    def __repr__(self) -> str:
        filters = ', '.join(_describe_filter(f) for f in self.filters)
        return f'EnsembleGroundTruth([{filters}])'
