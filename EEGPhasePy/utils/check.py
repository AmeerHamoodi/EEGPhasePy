'''
Input validation shared by every public function.

Every check names the argument it validates, so errors read the same way
everywhere: ``"<name> must be ..."``. Numbers are accepted as any
``numbers.Integral`` / ``numbers.Real`` (Python or NumPy scalars), arrays as
anything ``numpy.asarray`` turns into a real numeric array.
'''
from numbers import Integral, Real
from typing import Any, Optional, Sequence, Tuple

import numpy as np


def _describe_ndim(ndim: int) -> str:
    return 'a scalar' if ndim == 0 else f'a {ndim}D array'


def _check_bool(value: Any, name: str) -> bool:
    '''
    Validate a boolean flag. Python and NumPy booleans are accepted; ints
    such as 0 or 1 are not

    Returns
    -------
    bool
        The value as a Python bool
    '''
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be a bool')
    return bool(value)


def _check_int(value: Any, name: str, minimum: Optional[int] = None,
               allow_integer_float: bool = False) -> int:
    '''
    Validate an integer. Any ``numbers.Integral`` (e.g. ``int`` or
    ``numpy.int64``) is accepted, but not booleans

    Parameters
    ----------
    value : Any
        Value to validate
    name : str
        Name used in validation error messages
    minimum : int | None
        Smallest allowed value
    allow_integer_float : bool
        Also accept real numbers with an integer value, such as ``1000.0``
        (MNE stores ``raw.info['sfreq']`` as a float)

    Returns
    -------
    int
        The value as a Python int
    '''
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f'{name} must be an int')
    if isinstance(value, Integral):
        value = int(value)
    elif allow_integer_float and isinstance(value, Real):
        if not np.isfinite(float(value)) or not float(value).is_integer():
            raise TypeError(
                f'{name} must be an int or an integer-valued float, got '
                f'{value!r}')
        value = int(value)
    else:
        raise TypeError(
            f'{name} must be an int' +
            (' or an integer-valued float' if allow_integer_float else '') +
            f', got {type(value).__name__}')

    if minimum is not None and value < minimum:
        raise ValueError(f'{name} must be at least {minimum}, got {value}')
    return value


def _check_real_number(value: Any, name: str, non_negative: bool = False,
                       positive: bool = False) -> float:
    '''
    Validate and convert a finite real-valued scalar. Any ``numbers.Real``
    (e.g. ``int``, ``float``, ``numpy.float32``) is accepted, but not
    booleans

    Parameters
    ----------
    value : Any
        Value to validate
    name : str
        Name used in validation error messages
    non_negative : bool
        Whether to require the value to be greater than or equal to zero
    positive : bool
        Whether to require the value to be greater than zero

    Returns
    -------
    float
        The validated value converted to a Python float
    '''
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f'{name} must be a real number')

    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f'{name} must be finite') from error

    if not np.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if non_negative and value < 0:
        raise ValueError(f'{name} must be non-negative')
    if positive and value <= 0:
        raise ValueError(f'{name} must be positive')

    return value


def _check_ndim(array: np.ndarray, ndims: Sequence[int], name: str) -> None:
    '''
    Require ``array`` to have one of the given numbers of dimensions
    '''
    if array.ndim not in ndims:
        expected = ' or '.join(f'{ndim}D' for ndim in ndims)
        raise ValueError(
            f'{name} must be a {expected} array, got '
            f'{_describe_ndim(array.ndim)}')


def _check_real_array(value: Any, name: str, contents: str = 'values',
                      ndim: Optional[Sequence[int]] = None) -> np.ndarray:
    '''
    Convert an array-like value and require finite real numeric elements.
    Strings, dicts, booleans and complex numbers are rejected

    Parameters
    ----------
    value : array_like
        Array-like value to validate
    name : str
        Name used in validation error messages
    contents : str
        Description of the array elements for validation messages
    ndim : sequence of int | None
        Allowed numbers of dimensions, e.g. ``(1,)``. None allows any

    Returns
    -------
    numpy.ndarray
        The validated array
    '''
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f'{name} must be a rectangular numeric array') from error

    if not np.issubdtype(array.dtype, np.number) or \
            np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(
            f'{name} must contain real numeric {contents}')
    if ndim is not None:
        _check_ndim(array, ndim, name)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must contain only finite {contents}')

    return array


def _check_choice(value: Any, name: str, choices: Sequence[str]) -> str:
    '''
    Require ``value`` to be one of ``choices``
    '''
    if not isinstance(value, str) or value not in choices:
        raise ValueError(
            f'{name} must be one of {tuple(choices)}, got {value!r}')
    return value


def _filter_form(coefficients: np.ndarray) -> Optional[str]:
    '''
    Classify a validated coefficient array as FIR, (b, a) or SOS.

    A 1D array is an FIR numerator. A 2D array with 6 columns whose leading
    denominator coefficients (column 3) are all 1, as ``scipy.signal``
    produces with ``output='sos'``, is a second-order-sections array. Any
    other 2-row array is a (numerator, denominator) pair

    Parameters
    ----------
    coefficients : numpy.ndarray
        Filter coefficients

    Returns
    -------
    str
        ``'fir'``, ``'ba'`` or ``'sos'``, or None if the shape matches none
    '''
    if coefficients.ndim == 1:
        return 'fir'
    if coefficients.ndim != 2:
        return None
    if coefficients.shape[1] == 6 and coefficients.shape[0] >= 1 and \
            np.all(coefficients[:, 3] == 1):
        return 'sos'
    if coefficients.shape[0] == 2:
        return 'ba'
    return None


def _check_filter_coefficients(
        value: Any,
        name: str = 'real_time_filter') -> Tuple[np.ndarray, int, int]:
    '''
    Validate FIR, (numerator, denominator) or second-order-sections (SOS)
    filter coefficients, and check that IIR filters are stable.

    Returns
    -------
    tuple
        The coefficient array, numerator length, and denominator length.
        For SOS filters both lengths are the order of the equivalent
        (numerator, denominator) filter plus one, which is what
        ``scipy.signal.sosfiltfilt`` pads by
    '''
    coefficients = _check_real_array(value, name, contents='coefficients',
                                     ndim=(1, 2))
    form = _filter_form(coefficients)
    if form is None:
        raise ValueError(
            f'{name} must be a 1D numerator or a 2-row '
            '(numerator, denominator) array, or an (n_sections, 6) array '
            'of second-order sections')

    if form == 'fir':
        numerator_length = len(coefficients)
        denominator_length = 1
    elif form == 'ba':
        numerator_length, denominator_length = map(len, coefficients)
    else:
        numerator_length = denominator_length = 2 * len(coefficients) + 1

    if numerator_length == 0 or denominator_length == 0:
        raise ValueError(f'{name} coefficients cannot be empty')

    if form == 'ba':
        denominators = coefficients[1:]
    elif form == 'sos':
        denominators = coefficients[:, 3:]
    else:
        denominators = []

    for denominator in denominators:
        if denominator[0] == 0:
            raise ValueError(
                f'{name} has a leading denominator coefficient of 0')
        poles = np.roots(denominator)
        if len(poles) > 0 and np.max(np.abs(poles)) >= 1:
            message = (f'{name} is unstable: it has a pole at |z| = '
                       f'{np.max(np.abs(poles)):.4g}, on or outside the '
                       'unit circle, so filtering would produce '
                       'non-finite or meaningless values.')
            if form == 'ba':
                message += (
                    ' High-order IIR filters lose precision in '
                    '(numerator, denominator) form; design the filter as '
                    'second-order sections instead, e.g. '
                    "scipy.signal.butter(..., output='sos')")
            raise ValueError(message)

    return coefficients, numerator_length, denominator_length


def _check_triggers(value: Any, n_samples: int,
                    name: str = 'triggers') -> np.ndarray:
    '''
    Validate trigger sample indices against a recording length.

    Triggers must be a 1D array of whole numbers in the range
    [0, n_samples). Negative indices are rejected rather than counted from
    the end of the recording. Floats are accepted only if every value is a
    whole number.

    Parameters
    ----------
    value : array_like
        Trigger sample indices
    n_samples : int
        Number of samples in the recording the triggers index into
    name : str
        Name used in validation error messages

    Returns
    -------
    numpy.ndarray
        The triggers as an int64 array
    '''
    try:
        triggers = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f'{name} must be a rectangular numeric array') from error
    _check_ndim(triggers, (1,), name)
    if triggers.size == 0:
        return triggers.astype(np.int64)

    if np.issubdtype(triggers.dtype, np.integer):
        triggers = triggers.astype(np.int64)
    elif np.issubdtype(triggers.dtype, np.floating):
        if not np.all(np.isfinite(triggers)) or \
                not np.all(triggers == np.round(triggers)):
            raise TypeError(
                f'{name} must be whole-number sample indices')
        triggers = triggers.astype(np.int64)
    else:
        raise TypeError(f'{name} must be integer sample indices')

    out_of_range = (triggers < 0) | (triggers >= n_samples)
    if np.any(out_of_range):
        bad = triggers[out_of_range]
        raise ValueError(
            f'{name} must be sample indices in the range [0, {n_samples}) '
            f'for data with {n_samples} samples; {len(bad)} are out of '
            f'range (first: {bad[0]})')

    return triggers
