'''
Circular statistics for phases at trigger times.

Every function takes phases in degrees by default (``degree=True``), matching
the rest of the library; pass ``degree=False`` for radians. Formulas follow
:cite:t:`Zar2010-bs` (chapters 26 and 27).
'''
from collections import namedtuple
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
import scipy.stats as stats

from .utils.check import (
    _check_bool,
    _check_int,
    _check_real_array,
    _check_real_number,
)

RayleighResult = namedtuple('RayleighResult', ['statistic', 'pvalue'])
RayleighResult.__doc__ = 'Result of :func:`rayleigh_test`'
RayleighResult.statistic.__doc__ = "Rayleigh's :math:`Z = n R^2`"
RayleighResult.pvalue.__doc__ = (
    'Probability of a resultant length at least this large if phases were '
    'uniformly distributed')

VTestResult = namedtuple('VTestResult', ['statistic', 'pvalue'])
VTestResult.__doc__ = 'Result of :func:`v_test`'
VTestResult.statistic.__doc__ = (
    'The normalized test statistic :math:`u = V \\sqrt{2 / n}`, where '
    ':math:`V = n R \\cos(\\bar{\\theta} - \\mu_0)`')
VTestResult.pvalue.__doc__ = (
    'One-sided probability of a :math:`u` at least this large if phases '
    'were uniformly distributed')

ConfidenceInterval = namedtuple('ConfidenceInterval', ['low', 'high'])
ConfidenceInterval.__doc__ = (
    'Confidence interval of a circular mean, from '
    ':func:`bootstrap_mean_phase_ci`. The interval runs counter-clockwise '
    'from ``low`` to ``high``, so it contains 0 when ``low > high``')
ConfidenceInterval.low.__doc__ = (
    'Lower bound, in [0, 360) degrees or [0, :math:`2\\pi`) radians')
ConfidenceInterval.high.__doc__ = 'Upper bound, in the same range as ``low``'


def _to_radians(phase: npt.ArrayLike, degree: bool,
                name: str = 'phase') -> np.ndarray:
    degree = _check_bool(degree, 'degree')
    phase = _check_real_array(phase, name, contents='phases', ndim=(1,))
    phase = phase.astype(float)
    return np.deg2rad(phase) if degree else phase


def _from_radians(phase: float, degree: bool) -> float:
    if np.isnan(phase):
        return phase
    if degree:
        return float(np.rad2deg(phase) % 360)
    return float(phase % (2 * np.pi))


def resultant_vector_length(phase: npt.ArrayLike,
                            degree: bool = True) -> float:
    '''
    Mean resultant vector length :math:`R` of a set of phases.

    :math:`R = |\\frac{1}{n} \\sum_k e^{i \\theta_k}|` ranges from 0
    (phases spread evenly around the circle) to 1 (identical phases). For
    phases measured at trigger times it is also called the phase-locking
    value (PLV) or inter-trial phase coherence (ITC).

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    degree : bool
        Whether ``phase`` is in degrees

    Returns
    -------
    R : float
        The resultant vector length. nan if there are no phases
    '''
    phase = _to_radians(phase, degree)
    if len(phase) == 0:
        return np.nan
    return float(np.abs(np.mean(np.exp(1j * phase))))


def circular_std(phase: npt.ArrayLike, degree: bool = True) -> float:
    '''
    Circular standard deviation :math:`\\sqrt{-2 \\ln R}`, where :math:`R`
    is the :func:`resultant_vector_length` (as ``scipy.stats.circstd``).

    It is close to the linear standard deviation for concentrated phases,
    and grows without bound as :math:`R` approaches 0.

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    degree : bool
        Whether ``phase`` is in degrees, and whether to return the standard
        deviation in degrees

    Returns
    -------
    std : float
        The circular standard deviation. nan if there are no phases
    '''
    radians = _to_radians(phase, degree)
    if len(radians) == 0:
        return np.nan
    std = float(stats.circstd(radians))
    return float(np.rad2deg(std)) if degree else std


def circular_mean(phase: npt.ArrayLike, degree: bool = True) -> float:
    '''
    Circular mean of a set of phases

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    degree : bool
        Whether ``phase`` is in degrees, and whether to return the mean in
        degrees

    Returns
    -------
    mean : float
        The circular mean in [0, 360) degrees or [0, :math:`2\\pi`)
        radians. nan if there are no phases
    '''
    radians = _to_radians(phase, degree)
    if len(radians) == 0:
        return np.nan
    return _from_radians(np.angle(np.mean(np.exp(1j * radians))), degree)


def angular_error(phase: npt.ArrayLike, reference: npt.ArrayLike,
                  degree: bool = True) -> np.ndarray:
    '''
    Signed angular error of each phase relative to its reference phase,
    taking the shorter way around the circle

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    reference : array_like (n_phases,)
        The true phase each value of ``phase`` is compared with, in the same
        units
    degree : bool
        Whether ``phase`` and ``reference`` are in degrees, and whether to
        return the errors in degrees

    Returns
    -------
    error : array (n_phases,)
        ``phase - reference`` wrapped to [-180, 180) degrees or
        [:math:`-\\pi`, :math:`\\pi`) radians. Positive errors are ahead of
        the reference
    '''
    degree = _check_bool(degree, 'degree')
    phase = _check_real_array(phase, 'phase', contents='phases', ndim=(1,))
    reference = _check_real_array(reference, 'reference', contents='phases',
                                  ndim=(1,))
    if len(phase) != len(reference):
        raise ValueError(
            f'phase and reference must have the same length, got '
            f'{len(phase)} and {len(reference)}')

    half_circle = 180.0 if degree else np.pi
    difference = phase.astype(float) - reference.astype(float)
    error = (difference + half_circle) % (2 * half_circle) - half_circle
    # rounding in the modulo can land exactly on the excluded upper bound
    error[error >= half_circle] = -half_circle
    return error


def mean_angular_error(phase: npt.ArrayLike, reference: npt.ArrayLike,
                       degree: bool = True) -> float:
    '''
    Mean absolute :func:`angular_error` between phases and their references

    ``1 - mean_angular_error / 180`` (in degrees) is the accuracy used
    throughout the library, where 0.5 is chance.

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    reference : array_like (n_phases,)
        The true phase each value of ``phase`` is compared with, in the same
        units
    degree : bool
        Whether ``phase`` and ``reference`` are in degrees, and whether to
        return the error in degrees

    Returns
    -------
    error : float
        The mean absolute error, from 0 to 180 degrees or 0 to
        :math:`\\pi` radians. nan if there are no phases
    '''
    error = angular_error(phase, reference, degree)
    if len(error) == 0:
        return np.nan
    return float(np.mean(np.abs(error)))


def rayleigh_test(phase: npt.ArrayLike,
                  degree: bool = True) -> RayleighResult:
    '''
    Rayleigh test for non-uniformity of circular data.

    Tests the null hypothesis that phases are uniformly distributed around
    the circle against the alternative of a unimodal distribution. A small
    p-value means trigger phases are concentrated, but not where: use
    :func:`v_test` to test against a specific target phase.

    The p-value uses the approximation of :cite:t:`Zar2010-bs` (eq. 27.4),
    which is accurate for :math:`n \\geq 10` and conservative below.

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    degree : bool
        Whether ``phase`` is in degrees

    Returns
    -------
    result : RayleighResult
        ``statistic`` (:math:`Z = n R^2`) and ``pvalue``. Both are nan if
        there are no phases
    '''
    radians = _to_radians(phase, degree)
    n = len(radians)
    if n == 0:
        return RayleighResult(np.nan, np.nan)

    resultant = n * np.abs(np.mean(np.exp(1j * radians)))
    z = resultant ** 2 / n
    pvalue = np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - resultant ** 2))
                    - (1 + 2 * n))
    return RayleighResult(float(z), float(np.clip(pvalue, 0, 1)))


def v_test(phase: npt.ArrayLike, target_phase: Union[int, float],
           degree: bool = True) -> VTestResult:
    '''
    V-test for non-uniformity of circular data against a known mean
    direction.

    Tests the null hypothesis that phases are uniformly distributed against
    the alternative that they are concentrated around ``target_phase``. It
    is more powerful than :func:`rayleigh_test` when the expected phase is
    known in advance, as it is for phase-targeted stimulation.

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    target_phase : int | float
        The expected phase, in the same units as ``phase``
    degree : bool
        Whether ``phase`` and ``target_phase`` are in degrees

    Returns
    -------
    result : VTestResult
        ``statistic`` (:math:`u`) and one-sided ``pvalue`` from the normal
        approximation. Both are nan if there are no phases
    '''
    radians = _to_radians(phase, degree)
    target_phase = _check_real_number(target_phase, 'target_phase')
    target = np.deg2rad(target_phase) if degree else target_phase
    n = len(radians)
    if n == 0:
        return VTestResult(np.nan, np.nan)

    v = np.sum(np.cos(radians - target))
    u = v * np.sqrt(2 / n)
    return VTestResult(float(u), float(stats.norm.sf(u)))


def bootstrap_mean_phase_ci(phase: npt.ArrayLike,
                            confidence: float = 0.95,
                            n_bootstrap: int = 10000,
                            degree: bool = True,
                            random_state: Optional[Union[
                                int, np.random.Generator]] = None) \
        -> ConfidenceInterval:
    '''
    Bootstrap percentile confidence interval for the circular mean phase.

    Phases are resampled with replacement ``n_bootstrap`` times. The
    interval is formed from the percentiles of each resample's circular mean
    relative to the observed circular mean, so it is not affected by the
    wrap at 0/360 degrees.

    Parameters
    ----------
    phase : array_like (n_phases,)
        Phases in degrees, or radians if ``degree`` is False
    confidence : float
        Confidence level in (0, 1)
    n_bootstrap : int
        Number of bootstrap resamples
    degree : bool
        Whether ``phase`` is in degrees, and whether to return the interval
        in degrees
    random_state : int | numpy.random.Generator | None
        Seed or generator, for reproducible intervals

    Returns
    -------
    ci : ConfidenceInterval
        ``low`` and ``high``, wrapped to [0, 360) (or [0, :math:`2\\pi`)).
        The interval runs counter-clockwise from ``low`` to ``high``. Both
        are nan if there are fewer than 2 phases
    '''
    radians = _to_radians(phase, degree)
    confidence = _check_real_number(confidence, 'confidence', positive=True)
    if confidence >= 1:
        raise ValueError('confidence must be less than 1')
    n_bootstrap = _check_int(n_bootstrap, 'n_bootstrap', minimum=1)
    if random_state is not None and \
            not isinstance(random_state, np.random.Generator):
        random_state = _check_int(random_state, 'random_state', minimum=0)

    n = len(radians)
    if n < 2:
        return ConfidenceInterval(np.nan, np.nan)

    rng = np.random.default_rng(random_state)
    phasors = np.exp(1j * radians)
    observed_mean = np.angle(np.mean(phasors))

    # resample in chunks so memory stays bounded for many triggers
    chunk = max(1, 1_000_000 // n)
    deviations = np.empty(n_bootstrap)
    for start in range(0, n_bootstrap, chunk):
        size = min(chunk, n_bootstrap - start)
        resampled = phasors[rng.integers(0, n, (size, n))].mean(axis=1)
        deviations[start:start + size] = np.angle(
            resampled * np.exp(-1j * observed_mean))

    alpha = 1 - confidence
    low, high = np.percentile(deviations,
                              [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return ConfidenceInterval(_from_radians(observed_mean + low, degree),
                              _from_radians(observed_mean + high, degree))
