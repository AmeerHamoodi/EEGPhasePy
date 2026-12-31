from typing import Optional

import numpy as np
import numpy.typing as npt
import scipy.signal as signal

from .check import _filter_form


def _filtfilt(dsp_filter: npt.ArrayLike, data: npt.ArrayLike,
              padlen: Optional[int] = None) -> np.ndarray:
    '''
    Forward/backward filter ``data`` along its last axis with an FIR,
    (numerator, denominator) or second-order-sections filter

    Parameters
    ----------
    dsp_filter : array_like (n_parameters) | array_like (2, n_parameters)
                 | array_like (n_sections, 6)
        Filter to apply: an FIR numerator, a (numerator, denominator) pair or
        second-order sections
    data : array_like (..., n_samples)
        Data to filter
    padlen : int | None
        Number of samples to pad both ends with before filtering. Must be
        smaller than ``n_samples``. None uses SciPy's default, about three
        filter lengths

    Returns
    -------
    filtered_data : array (..., n_samples)
        Data after filtering
    '''
    coefficients = np.asarray(dsp_filter)
    form = _filter_form(coefficients)
    if form == 'sos':
        return signal.sosfiltfilt(coefficients, data, padlen=padlen)
    if form == 'ba':
        return signal.filtfilt(coefficients[0], coefficients[1], data,
                               padlen=padlen)
    if form == 'fir':
        return signal.filtfilt(coefficients, 1.0, data, padlen=padlen)
    raise ValueError(
        'filter must be a 1D numerator or a 2-row (numerator, '
        'denominator) array, or an (n_sections, 6) array of '
        'second-order sections')
