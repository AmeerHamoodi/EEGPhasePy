import numpy as np
import numpy.typing as npt
import scipy.signal as signal

from .check import _filter_form


def _filtfilt(dsp_filter: npt.ArrayLike, data: npt.ArrayLike) -> np.ndarray:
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

    Returns
    -------
    filtered_data : array (..., n_samples)
        Data after filtering
    '''
    coefficients = np.asarray(dsp_filter)
    form = _filter_form(coefficients)
    if form == 'sos':
        return signal.sosfiltfilt(coefficients, data)
    if form == 'ba':
        return signal.filtfilt(coefficients[0], coefficients[1], data)
    if form == 'fir':
        return signal.filtfilt(coefficients, 1.0, data)
    raise ValueError(
        'filter must be a 1D numerator or a 2-row (numerator, '
        'denominator) array, or an (n_sections, 6) array of '
        'second-order sections')
