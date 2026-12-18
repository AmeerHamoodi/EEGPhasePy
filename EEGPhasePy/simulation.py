'''
Pseudo-real-time simulation of a phase-triggered experiment on a recording.
'''
import inspect
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import numpy.typing as npt

from .estimators.estimator import Estimator
from .utils.check import _check_int, _check_real_array, _check_real_number


@dataclass(frozen=True)
class SimulationResult:
    '''
    Outcome of :func:`simulate`

    Attributes
    ----------
    triggers : array (n_triggers,)
        Sample at which each stimulus was delivered. Pass these to
        :py:meth:`~EEGPhasePy.estimators.Estimator.compute_phase_stats` and
        the other ``*_from_triggers`` methods
    decision_samples : array (n_triggers,)
        For each trigger, the current time when the estimator decided to
        stimulate: the sample after the last one it had received
    estimated_phases : array (n_triggers,)
        Phase in degrees the estimator reported at each decision
    n_windows : int
        Number of windows passed to ``predict``
    '''
    triggers: np.ndarray
    decision_samples: np.ndarray
    estimated_phases: np.ndarray
    n_windows: int


def simulate(estimator: Estimator,
             data: npt.ArrayLike,
             target_phase: Union[int, float],
             *,
             tolerance: Union[int, float] = 5,
             packet_size: int = 1,
             latency: int = 0,
             refractory: int = 0,
             refractory_jitter: int = 0,
             start: Optional[int] = None,
             predict_kwargs: Optional[Dict[str, Any]] = None,
             random_state: Optional[Union[int, np.random.Generator]] = None) \
        -> SimulationResult:
    '''
    Replay a recording through an estimator as if it arrived in real time.

    The recording is delivered in packets of ``packet_size`` samples, as an
    amplifier sends it. After each packet the estimator sees only the most
    recent ``window_len`` ms received so far, so it can never use future
    data, and calls ``predict(window, target_phase, tolerance)``:

    * estimators that only report the current phase (PHASTIMATE, EPN)
      trigger when ``is_at_target`` is True. The stimulus is delivered
      ``latency`` samples after the decision, so phases measured at the
      triggers include the effect of latency
    * estimators that predict when the target will occur (ETP) schedule the
      stimulus ``samples_until_target`` samples after the decision. If their
      ``predict`` accepts ``min_samples_to_wait`` it is set to ``latency``,
      so no stimulus is scheduled sooner than the system can deliver it

    While a stimulus is scheduled and until ``refractory`` samples after it
    is delivered (the minimum inter-stimulus interval), no new stimulus is
    scheduled. ``refractory_jitter`` adds a random 0 to
    ``refractory_jitter`` samples to each interval, as many experiments do so
    stimuli do not lock to a rhythm in the data.

    Parameters
    ----------
    estimator : Estimator
        A fitted estimator
    data : array_like (n_samples,)
        Unfiltered recording from the target channel, e.g. after a spatial
        filter (see :mod:`EEGPhasePy.spatial`)
    target_phase : int | float
        Target phase in degrees. 0 is a peak and 180 is a trough
    tolerance : int | float
        Tolerance in degrees passed to ``predict``
    packet_size : int
        Number of samples per amplifier packet. ``predict`` is called once
        per packet
    latency : int
        Delay in samples between the last sample of a window and the
        earliest time a stimulus can be delivered: amplifier transmission,
        computation and stimulator delay
    refractory : int
        Minimum number of samples between consecutive stimuli
    refractory_jitter : int
        Maximum number of samples of uniform random jitter added to
        ``refractory`` after each stimulus
    start : int | None
        Number of samples received before the first ``predict`` call. Must
        be at least one window. Defaults to the first packet boundary at or
        after one window
    predict_kwargs : dict | None
        Extra keyword arguments for ``predict``
    random_state : int | numpy.random.Generator | None
        Seed or generator for ``refractory_jitter``

    Returns
    -------
    result : SimulationResult
        Stimulus samples and the decisions that produced them. Stimuli that
        would land after the end of ``data`` are dropped

    Examples
    --------
    >>> result = simulate(phastimate, recording, target_phase=0,
    ...                   tolerance=10, packet_size=10, latency=5,
    ...                   refractory=fs)  # doctest: +SKIP
    >>> phastimate.compute_phase_stats(recording, result.triggers,
    ...                                target_phase=0)  # doctest: +SKIP
    '''
    if not isinstance(estimator, Estimator):
        raise TypeError('estimator must be an EEGPhasePy Estimator')
    data = _check_real_array(data, 'data', contents='samples',
                             ndim=(1,)).astype(float, copy=False)
    target_phase = _check_real_number(target_phase, 'target_phase')
    tolerance = _check_real_number(tolerance, 'tolerance', non_negative=True)
    packet_size = _check_int(packet_size, 'packet_size', minimum=1)
    latency = _check_int(latency, 'latency', minimum=0)
    refractory = _check_int(refractory, 'refractory', minimum=0)
    refractory_jitter = _check_int(refractory_jitter, 'refractory_jitter',
                                   minimum=0)
    if random_state is not None and \
            not isinstance(random_state, np.random.Generator):
        random_state = _check_int(random_state, 'random_state', minimum=0)
    rng = np.random.default_rng(random_state)
    predict_kwargs = dict(predict_kwargs or {})

    window_len = estimator._ms_to_samples(estimator.window_len)
    if start is None:
        start = -(-window_len // packet_size) * packet_size
    else:
        start = _check_int(start, 'start', minimum=window_len)
    if start > len(data):
        raise ValueError(
            f'data is too short: {len(data)} samples, but the first window '
            f'needs {start}')

    predict_parameters = inspect.signature(estimator.predict).parameters
    if 'min_samples_to_wait' in predict_parameters:
        predict_kwargs.setdefault('min_samples_to_wait', latency)

    triggers, decisions, phases = [], [], []
    last_trigger = None
    interval = refractory
    n_windows = 0

    for now in range(start, len(data) + 1, packet_size):
        if last_trigger is not None and (
                now <= last_trigger or
                now + latency < last_trigger + interval):
            continue

        prediction = estimator.predict(data[now - window_len:now],
                                       target_phase, tolerance,
                                       **predict_kwargs)
        n_windows += 1

        if prediction.samples_until_target is not None:
            trigger = now + max(int(prediction.samples_until_target),
                                latency)
        elif prediction.is_at_target:
            trigger = now + latency
        else:
            continue

        if last_trigger is not None and \
                trigger < last_trigger + interval:
            continue
        if trigger >= len(data):
            continue

        triggers.append(trigger)
        decisions.append(now)
        phases.append(prediction.phase)
        last_trigger = trigger
        interval = refractory + int(rng.integers(0, refractory_jitter + 1))

    return SimulationResult(
        triggers=np.array(triggers, dtype=np.int64),
        decision_samples=np.array(decisions, dtype=np.int64),
        estimated_phases=np.array(phases, dtype=float),
        n_windows=n_windows)
