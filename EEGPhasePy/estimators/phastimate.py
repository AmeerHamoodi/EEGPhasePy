import importlib
import logging
import math
from types import ModuleType

import numpy as np
import numpy.typing as npt
import scipy.linalg as linalg
import scipy.signal as signal
from typing import Literal, Optional, Tuple, Union

from .estimator import Estimator, PredictionResult
from ..utils.check import (
    _check_choice,
    _check_int,
    _check_real_array,
    _check_real_number,
)

logger = logging.getLogger(__name__)

_OPTIMIZE_METHODS = ("bayesian", "genetic")
_OBJECTIVES = ("phase_error", "trigger_accuracy")

# number of windows filtered at once while preparing optimization data;
# bounds the size of the temporary arrays
_FILTER_CHUNK = 1024


def _import_optional(module: str, package: str) -> ModuleType:
    '''
    Import an optional dependency, pointing to the ``optimize`` extra if it
    is missing
    '''
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(
            "PHASTIMATE.optimize_parameters requires the optional "
            f"dependency '{package}'. Install it with: "
            "pip install 'eegphasepy[optimize]'") from error


class PHASTIMATE(Estimator):
    '''
    Class for the PHASTIMATE algorithm created by :cite:t:`Zrenner2020-zb`

    If you use this class, please cite :cite:t:`Zrenner2020-zb`

    PHASTIMATE uses an autoregressive approach to fill in data impacted by
    filter edge effects then applies a hilbert transform to extract the phase
    at the current time. It is best used in real-time environments where
    minimal delay in your system (particularly EEG -> computer) is guaranteed,
    because forward forecasting more than a couple of milliseconds beyond t = 0
    typically results in inaccurate phase predictions. When a delay cannot be
    avoided, pass its length to :py:meth:`estimate_phase` as ``horizon``;
    accuracy falls the further ahead the phase is forecast

    PHASTIMATE also comes with Bayesian and genetic optimization of
    ``window_edge`` and ``ar_order`` (see :py:meth:`optimize_parameters`).
    Our implementation of PHASTIMATE does not include optimization over
    filter parameters.

    Parameters
    ----------
    real_time_filter
        Filter parameters for filter to apply for predicting phase.
        Accounts for FIR or IIR filters
    ground_truth_filter
        Filter parameters for identifying "true" phase. See
        :cite:t:`Zrenner2020-zb` for an in-depth discussion
        on "true" phase. Accounts for FIR or IIR filters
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
        remove from both ends of the window after applying `real_time_filter`
    ar_order : int
        The order for the auto-regressive model. Must be at least 1 and
        smaller than the number of samples left after removing
        ``window_edge`` from both ends of a ``window_len`` window
    '''

    def __init__(self, real_time_filter: npt.ArrayLike,
                 ground_truth_filter: npt.ArrayLike,
                 sampling_rate: int,
                 window_len: int = 500,
                 window_edge: int = 40,
                 ar_order: int = 30) -> None:
        '''
        Constructor for PHASTIMATE class

        Parameters
        ----------
        real_time_filter
            Filter parameters for filter to apply for predicting phase.
            Accounts for FIR or IIR filters
        ground_truth_filter
            Filter parameters for identifying "true" phase. See
            :cite:t:`Zrenner2020-zb` for an in-depth discussion
            on "true" phase. Accounts for FIR or IIR filters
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
            remove from both ends of the window after applying
            `real_time_filter`
        ar_order : int
            The order for the auto-regressive model
        '''
        super().__init__(real_time_filter, ground_truth_filter,
                         sampling_rate, window_len, window_edge)

        ar_order = _check_int(ar_order, 'ar_order')
        self._check_ar_order(ar_order, self._ms_to_samples(window_len),
                             self._ms_to_samples(window_edge))
        self.ar_order = ar_order

    @staticmethod
    def _check_ar_order(ar_order: int, n_window: int, edge: int) -> None:
        '''
        Check that ``ar_order`` can be fitted to a window of ``n_window``
        samples once ``edge`` samples are removed from both ends
        '''
        if ar_order < 1:
            raise ValueError(f"ar_order must be at least 1, got {ar_order}")
        n_usable = n_window - 2 * edge
        if ar_order >= n_usable:
            raise ValueError(
                f"ar_order ({ar_order}) must be smaller than the number of "
                f"samples left after edge removal ({n_usable} = {n_window} "
                f"window samples - 2 x {edge} edge samples). Decrease "
                "ar_order or window_edge, or increase window_len")

    @staticmethod
    def _yule_walker(data: np.ndarray, order: int) -> np.ndarray:
        '''
        Yule-Walker AR coefficients for every row of ``data``

        Uses the biased autocorrelation estimate (statsmodels'
        ``method='mle'``, MATLAB's ``aryule``)

        Parameters
        ----------
        data : array (n_rows, n_samples)
            Time series, one per row
        order : int
            AR order

        Returns
        -------
        ar_params : array (n_rows, order)
            AR coefficients (phi_1, ..., phi_p) for each row
        '''
        data = data - data.mean(axis=-1, keepdims=True)
        n_samples = data.shape[-1]
        n_fft = 1 << (2 * n_samples - 1).bit_length()
        spectrum = np.fft.rfft(data, n_fft, axis=-1)
        autocorr = np.fft.irfft(spectrum * spectrum.conj(), n_fft,
                                axis=-1)[:, :order + 1] / n_samples

        ar_params = np.zeros((data.shape[0], order))
        for i, r in enumerate(autocorr):
            if r[0] <= 0:
                # a flat window has no AR structure; forecast zeros
                continue
            try:
                ar_params[i] = linalg.solve_toeplitz(r[:order], r[1:])
            except np.linalg.LinAlgError:
                continue
        return ar_params

    def _fit_ar(self, data: npt.ArrayLike,
                order: Optional[int] = None) -> np.ndarray:
        '''
        Fit AR coefficients to `data` with the Yule-Walker equations

        Uses the biased autocorrelation estimate (statsmodels'
        ``method='mle'``), the same estimator as MATLAB's ``aryule`` used by
        the original PHASTIMATE. Unlike the unbiased (``'adjusted'``)
        estimate, it always yields a stable model, so forecasts cannot blow up

        Parameters
        ----------
        data : array-like
            Filtered time series data.
        order : int | None
            AR order. Defaults to ``self.ar_order``

        Returns
        --------
        ar_params : ndarray
            AR coefficients (phi_1, ..., phi_p).
        '''
        order = self.ar_order if order is None else order
        data = np.asarray(data, dtype=float)
        return self._yule_walker(data[np.newaxis], order)[0]

    @staticmethod
    def _ar_forecast(data: npt.ArrayLike,
                     ar_params: npt.ArrayLike,
                     steps: int = 10) -> np.ndarray:
        """
        Forecast future values from an AR process.

        Parameters
        ----------
        data : array-like
            Time series data.
        ar_params : array-like
            AR coefficients (phi_1, ..., phi_p).
        steps : int
            Number of steps to forecast.

        Returns
        --------
        forecasted_data : ndarray
            The forecasted series
        """
        ar_params = np.asarray(ar_params, dtype=float)
        denominator = np.concatenate([[1.0], -ar_params])
        # initial state from the last p samples, most recent first
        past = np.asarray(data, dtype=float)[::-1][:len(ar_params)]
        with np.errstate(invalid='ignore', over='ignore'):
            initial_state = signal.lfiltic([1.0], denominator, past)
            forecast, _ = signal.lfilter([1.0], denominator,
                                         np.zeros(steps), zi=initial_state)
        return forecast

    def _ar_extend(self, filtered: np.ndarray, edge: int,
                   ar_order: int, horizon: int = 0) -> np.ndarray:
        '''
        Remove ``edge`` samples from both ends of each filtered window and
        replace them with an AR forecast of ``2 * edge + horizon`` samples

        Parameters
        ----------
        filtered : array (n_windows, n_samples)
            Filtered windows
        edge : int
            Edge in samples
        ar_order : int
            AR order
        horizon : int
            Number of extra samples to forecast

        Returns
        -------
        extended : array (n_windows, n_samples + horizon)
            Trimmed windows followed by their forecasts
        '''
        trimmed = filtered[:, edge:-edge]
        ar_params = self._yule_walker(trimmed, ar_order)
        extended = np.empty(
            (filtered.shape[0], filtered.shape[1] + horizon),
            dtype=filtered.dtype)
        extended[:, :trimmed.shape[1]] = trimmed
        for i in range(len(trimmed)):
            extended[i, trimmed.shape[1]:] = self._ar_forecast(
                trimmed[i], ar_params[i], 2 * edge + horizon)
        return extended

    def _estimate_phases(self, filtered: np.ndarray, edge: int,
                         ar_order: int, horizon: int = 0) -> np.ndarray:
        '''
        Phase in radians ``horizon`` samples after the current time (the
        sample after the window) of each filtered window
        '''
        analytic_signal = signal.hilbert(
            self._ar_extend(filtered, edge, ar_order, horizon), axis=-1)
        return np.angle(analytic_signal[:, -edge])

    # ------------------------------------------------------------------
    # optimization
    # ------------------------------------------------------------------

    def _default_bounds(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        '''
        Default search space shared by both optimizers

        ``window_edge``: from 5 ms (or 1 sample, whichever is longer) to
        min(60 ms, window_len / 8). ``ar_order``: from 1 to
        min(10 % of the sampling rate, samples left at the largest edge - 1)
        '''
        edge_low = max(5, math.ceil(1000 / self.sampling_rate))
        edge_high = int(min(60, self.window_len / 8))
        n_window = self._ms_to_samples(self.window_len)
        n_usable = n_window - 2 * self._ms_to_samples(edge_high)
        ar_high = int(min(0.1 * self.sampling_rate, n_usable - 1))
        return (edge_low, edge_high), (1, ar_high)

    def _check_bounds(self, edge_bounds: Optional[Tuple[int, int]],
                      ar_order_bounds: Optional[Tuple[int, int]]) \
            -> Tuple[Tuple[int, int], Tuple[int, int]]:
        default_edge, default_ar = self._default_bounds()
        edge_bounds = default_edge if edge_bounds is None else edge_bounds
        ar_order_bounds = default_ar if ar_order_bounds is None \
            else ar_order_bounds

        bounds = []
        for name, value in (("edge_bounds", edge_bounds),
                            ("ar_order_bounds", ar_order_bounds)):
            if len(value) != 2:
                raise ValueError(f"{name} must be a (low, high) pair")
            low = _check_int(value[0], f"{name}[0]", minimum=1)
            high = _check_int(value[1], f"{name}[1]", minimum=1)
            if low > high:
                raise ValueError(
                    f"{name} must satisfy low <= high, got {tuple(value)}")
            bounds.append((low, high))
        (edge_low, edge_high), (ar_low, ar_high) = bounds

        n_window = self._ms_to_samples(self.window_len)
        if self._ms_to_samples(edge_low) < 1:
            raise ValueError(
                f"edge_bounds lower limit ({edge_low} ms) is shorter than "
                "one sample at this sampling rate")
        if 2 * self._ms_to_samples(edge_high) >= n_window:
            raise ValueError(
                f"edge_bounds upper limit ({edge_high} ms) is too large for "
                f"window_len ({self.window_len} ms)")
        # every ar_order in range must be valid at the largest edge
        self._check_ar_order(ar_high, n_window,
                             self._ms_to_samples(edge_high))
        return (edge_low, edge_high), (ar_low, ar_high)

    def _prepare_windows(self, data: np.ndarray, step: int) -> dict:
        '''
        Filter every simulation window once and look up the ground-truth
        phase at the sample after each window. Filtering does not depend on
        ``window_edge`` or ``ar_order``, so the result is reused by every
        evaluation
        '''
        n_window = self._ms_to_samples(self.window_len)
        starts = np.arange(0, len(data) - n_window, step)
        if len(starts) == 0:
            raise ValueError(
                "data is too short for a single window of "
                f"{self.window_len} ms")

        filtered = np.empty((len(starts), n_window))
        offsets = np.arange(n_window)
        for i in range(0, len(starts), _FILTER_CHUNK):
            chunk = starts[i:i + _FILTER_CHUNK]
            filtered[i:i + len(chunk)] = self._filter_data(
                self.real_time_filter, data[chunk[:, np.newaxis] + offsets])

        analytic_signal = self._ground_truth_analytic_signal(data)
        return {
            'starts': starts,
            'filtered': filtered,
            'true_phase': np.angle(analytic_signal[starts + n_window]),
            'n_window': n_window,
        }

    def _score(self, windows: dict, edge_ms: int, ar_order: int,
               objective: str, target_phase: float, tolerance: float,
               min_triggers: int) -> float:
        '''
        Score one (window_edge, ar_order) candidate on prepared windows.
        Does not modify the estimator. Higher is better, in [0, 1]
        '''
        edge = self._ms_to_samples(edge_ms)
        estimated = self._estimate_phases(windows['filtered'], edge,
                                          ar_order)
        true_phase = windows['true_phase']

        if objective == "phase_error":
            # 1 - mean absolute circular error / 180 deg, over every window
            error = np.angle(np.exp(1j * (estimated - true_phase)))
            return float(1 - np.mean(np.abs(error)) / np.pi)

        # trigger_accuracy: replay the pseudo-real-time simulation. After a
        # trigger, the next window starts one window length (+ one step)
        # later, as in a sliding-window experiment
        starts = windows['starts']
        step = starts[1] - starts[0] if len(starts) > 1 else 1
        difference = np.abs(
            (np.rad2deg(estimated) - target_phase + 180) % 360 - 180)
        hits = difference <= tolerance

        triggered = []
        i = 0
        while i < len(starts):
            if hits[i]:
                triggered.append(i)
                i = int(np.searchsorted(
                    starts, starts[i] + windows['n_window'] + step))
            else:
                i += 1

        if len(triggered) < min_triggers:
            return 0.0
        return self._accuracy(true_phase[triggered], target_phase)

    def optimize_parameters(self,
                            data: npt.ArrayLike,
                            method: Literal["bayesian", "genetic"]
                            = "bayesian",
                            *,
                            objective: Literal["phase_error",
                                               "trigger_accuracy"]
                            = "phase_error",
                            target_phase: Union[int, float] = 0,
                            tolerance: Union[int, float] = 10,
                            min_triggers: int = 10,
                            step: Union[int, float] = 20,
                            validation_split: float = 0.0,
                            edge_bounds: Optional[Tuple[int, int]] = None,
                            ar_order_bounds: Optional[Tuple[int, int]] = None,
                            init_points: int = 10,
                            n_iter: int = 90,
                            num_generations: int = 10,
                            sol_per_pop: int = 10,
                            num_parents_mating: int = 4,
                            random_state: Optional[int] = None) -> dict:
        '''
        Optimize ``window_edge`` and ``ar_order`` on a recording.

        A pseudo-real-time simulation slides a ``window_len`` window over
        ``data`` in steps of ``step`` ms and scores each candidate
        ``(window_edge, ar_order)``. Candidates are scored without changing
        the estimator; only the best pair is assigned, once optimization
        finishes. If optimization raises or is interrupted, the estimator
        keeps its previous parameters.

        Both methods share the same search space, simulation and objective,
        and by default spend the same budget of about 100 evaluations, so
        their results are directly comparable.

        Progress is reported through the ``EEGPhasePy.estimators.phastimate``
        logger at INFO level (for example, enable it with
        ``logging.basicConfig(level=logging.INFO)``).

        Requires the optional dependencies ``bayesian-optimization`` and
        ``pygad``: ``pip install 'eegphasepy[optimize]'``.

        Parameters
        -----------
        data : np.ndarray[float] | list[float]
            The (n_samples,) array containing the unfiltered EEG data to use
            for optimization
        method : "bayesian" | "genetic"
            Bayesian optimization (``bayesian-optimization``) or a genetic
            algorithm (``pygad``)
        objective : "phase_error" | "trigger_accuracy"
            ``"phase_error"`` (default) scores the phase estimate of every
            window against the ground-truth phase, as
            ``1 - mean absolute circular error / 180°``. It uses every window,
            so it is smooth and much less noisy, and it does not depend on
            ``target_phase``. ``"trigger_accuracy"`` replays a
            phase-triggered experiment: a trigger fires when the estimated
            phase is within ``tolerance`` of ``target_phase``, and the score
            is the accuracy of the triggered phases to ``target_phase``
            (see :py:meth:`phase_accuracy_from_triggers`)
        target_phase : float | int
            Target phase in degrees (0 = peak, 180 = trough) for
            ``objective="trigger_accuracy"``
        tolerance : float | int
            Trigger tolerance in degrees for ``objective="trigger_accuracy"``
        min_triggers : int
            For ``objective="trigger_accuracy"``, candidates producing fewer
            triggers score 0, so a lucky handful of triggers cannot win
        step : float | int
            Simulation step in ms. Smaller steps evaluate more windows
            (slower, less noisy). With ``"trigger_accuracy"``, the phase
            advances ``360 * f * step / 1000`` degrees between windows (72° at
            10 Hz and 20 ms), so keep ``step`` small relative to
            ``tolerance`` or few triggers fire
        validation_split : float
            Fraction of ``data`` (taken from the end) held out from the
            search. The best parameters are then scored on it, giving an
            unbiased estimate in the returned ``validation_score``. 0 (default)
            uses all data for the search
        edge_bounds : (int, int) | None
            Inclusive ``window_edge`` search range in ms. Defaults to
            5 ms (at least one sample) to min(60 ms, ``window_len`` / 8)
        ar_order_bounds : (int, int) | None
            Inclusive ``ar_order`` search range. Defaults to 1 to
            min(10 % of ``sampling_rate``, samples left after removing the
            largest edge - 1)
        init_points : int
            Bayesian only: number of random initial evaluations
        n_iter : int
            Bayesian only: number of guided evaluations after the initial
            ones
        num_generations : int
            Genetic only: number of generations
        sol_per_pop : int
            Genetic only: population size. The defaults (10 solutions, 10
            generations, 1 elite kept) give about 100 evaluations, the same
            budget as the Bayesian defaults. Each generation mutates one of
            the two genes of each offspring
        num_parents_mating : int
            Genetic only: number of parents selected per generation
        random_state : int | None
            Seed for the optimizer, for reproducible results

        Returns
        --------
        result : dict
            ``window_edge`` and ``ar_order`` (also assigned to the
            estimator), ``score`` (objective on the search data),
            ``validation_score`` (objective on the held-out data, or None),
            ``n_evaluations`` (distinct candidates scored) and ``objective``
        '''
        data = _check_real_array(data, 'data', contents='samples',
                                 ndim=(1,)).astype(float, copy=False)

        _check_choice(method, 'method', _OPTIMIZE_METHODS)
        _check_choice(objective, 'objective', _OBJECTIVES)
        target_phase = _check_real_number(target_phase, 'target_phase')
        tolerance = _check_real_number(tolerance, 'tolerance',
                                       non_negative=True)
        step = _check_real_number(step, 'step', positive=True)
        validation_split = _check_real_number(
            validation_split, 'validation_split', non_negative=True)
        min_triggers = _check_int(min_triggers, "min_triggers", minimum=1)
        step_samples = self._ms_to_samples(step)
        if step_samples < 1:
            raise ValueError(
                f"step ({step} ms) is shorter than one sample")
        if validation_split >= 1:
            raise ValueError("validation_split must be less than 1")
        if random_state is not None:
            random_state = _check_int(random_state, "random_state",
                                      minimum=0)

        if method == "bayesian":
            init_points = _check_int(init_points, "init_points", minimum=1)
            n_iter = _check_int(n_iter, "n_iter", minimum=0)
        else:
            num_generations = _check_int(num_generations,
                                         "num_generations", minimum=1)
            sol_per_pop = _check_int(sol_per_pop, "sol_per_pop", minimum=2)
            num_parents_mating = _check_int(num_parents_mating,
                                            "num_parents_mating", minimum=1)
            if num_parents_mating > sol_per_pop:
                raise ValueError(
                    "num_parents_mating must be <= sol_per_pop")

        (edge_low, edge_high), (ar_low, ar_high) = self._check_bounds(
            edge_bounds, ar_order_bounds)

        split = int(len(data) * (1 - validation_split))
        windows = self._prepare_windows(data, step_samples)
        validation_windows = None
        if validation_split > 0:
            in_search = windows['starts'] + windows['n_window'] < split
            in_validation = windows['starts'] >= split
            if not in_search.any() or not in_validation.any():
                raise ValueError(
                    "validation_split leaves no complete window in the "
                    "search or validation data")
            validation_windows = {
                key: (value[in_validation] if key != 'n_window' else value)
                for key, value in windows.items()}
            windows = {
                key: (value[in_search] if key != 'n_window' else value)
                for key, value in windows.items()}

        score_settings = dict(objective=objective,
                              target_phase=target_phase,
                              tolerance=tolerance,
                              min_triggers=min_triggers)
        scores = {}

        def evaluate(edge_ms: int, ar_order: int) -> float:
            edge_ms = int(np.clip(edge_ms, edge_low, edge_high))
            ar_order = int(np.clip(ar_order, ar_low, ar_high))
            key = (edge_ms, ar_order)
            if key not in scores:
                scores[key] = self._score(windows, edge_ms, ar_order,
                                          **score_settings)
                logger.debug("window_edge=%d ms, ar_order=%d: %.4f",
                             edge_ms, ar_order, scores[key])
            return scores[key]

        logger.info("Starting %s optimization (%s objective, %d windows)",
                    method, objective, len(windows['starts']))

        if method == "bayesian":
            bayes_opt = _import_optional("bayes_opt", "bayesian-optimization")
            optimizer = bayes_opt.BayesianOptimization(
                f=lambda edge, ar_order: evaluate(round(edge),
                                                  round(ar_order)),
                pbounds={"edge": (edge_low, edge_high),
                         "ar_order": (ar_low, ar_high)},
                random_state=random_state,
                verbose=0,
                allow_duplicate_points=True)
            optimizer.maximize(init_points=init_points, n_iter=n_iter)
        else:
            pygad = _import_optional("pygad", "pygad")

            def on_generation(ga_instance) -> None:
                logger.info("Generation %d: best score %.4f",
                            ga_instance.generations_completed,
                            max(scores.values()))

            ga_instance = pygad.GA(
                num_generations=num_generations,
                num_parents_mating=num_parents_mating,
                fitness_func=lambda ga, solution, i: evaluate(
                    int(solution[0]), int(solution[1])),
                sol_per_pop=sol_per_pop,
                num_genes=2,
                gene_space=[range(edge_low, edge_high + 1),
                            range(ar_low, ar_high + 1)],
                gene_type=int,
                parent_selection_type="sss",
                keep_elitism=1,
                mutation_num_genes=1,
                on_generation=on_generation,
                random_seed=random_state,
                suppress_warnings=True)
            ga_instance.run()

        # ties resolve to the first candidate evaluated
        (best_edge, best_order), best_score = max(
            scores.items(), key=lambda item: item[1])

        validation_score = None
        if validation_windows is not None:
            validation_score = self._score(validation_windows, best_edge,
                                           best_order, **score_settings)

        self.window_edge = best_edge
        self.ar_order = best_order

        logger.info("Optimization complete: window_edge=%d ms, ar_order=%d, "
                    "score=%.4f%s", best_edge, best_order, best_score,
                    "" if validation_score is None
                    else ", validation score=%.4f" % validation_score)

        return {
            'window_edge': best_edge,
            'ar_order': best_order,
            'score': best_score,
            'validation_score': validation_score,
            'n_evaluations': len(scores),
            'objective': objective,
        }

    def fit(self, training_data: npt.ArrayLike,
            method: Optional[Literal["bayesian", "genetic"]] = None,
            **optimize_kwargs) -> 'PHASTIMATE':
        '''
        Fit PHASTIMATE to resting-state data.

        PHASTIMATE fits its autoregressive model to every window as it
        arrives, so it needs no training: with ``method=None`` (default)
        ``fit`` only validates ``training_data``. Pass ``method`` to tune
        ``window_edge`` and ``ar_order`` on ``training_data`` with
        :py:meth:`optimize_parameters`; its result is stored in
        ``optimization_result``.

        ``fit`` exists so PHASTIMATE shares the ``fit`` / ``estimate_phase``
        / ``predict`` interface of every estimator.

        Parameters
        ----------
        training_data : array_like (n_samples,)
            Unfiltered resting-state EEG from the target channel
        method : None | "bayesian" | "genetic"
            Optimizer to tune ``window_edge`` and ``ar_order`` with, or None
            to keep the current parameters
        **optimize_kwargs
            Passed to :py:meth:`optimize_parameters`. Only allowed with a
            ``method``

        Returns
        -------
        self
        '''
        if method is None:
            if optimize_kwargs:
                raise TypeError(
                    'optimization arguments '
                    f'{sorted(optimize_kwargs)} need a method; pass '
                    'method="bayesian" or method="genetic"')
            _check_real_array(training_data, 'training_data',
                              contents='samples', ndim=(1,))
            return self

        self.optimization_result = self.optimize_parameters(
            training_data, method, **optimize_kwargs)
        return self

    def estimate_phase(self, data: npt.ArrayLike,
                       horizon: int = 0) -> float:
        '''
        Estimate the phase at the current time, or ``horizon`` samples after
        it

        Parameters
        -----------
        data : np.ndarray[float] | list[float]
            The (n_samples,) array containing the unfiltered EEG data in the
            current window
        horizon : int
            Number of samples between the current time (the sample
            immediately after the window) and the sample to estimate the
            phase at. Accuracy falls as ``horizon`` grows, so keep it as
            short as possible

        Returns
        --------
        phase : float
            Estimated phase in degrees (0 to 360) ``horizon`` samples after
            the current time. 0 is a peak and 180 is a trough
        '''
        window = self._check_window(data)
        horizon = _check_int(horizon, 'horizon', minimum=0)

        edge = self._ms_to_samples(self.window_edge)
        self._check_ar_order(self.ar_order, len(window), edge)

        filtered_data = self._filter_data(self.real_time_filter, window)
        full_data = self._ar_extend(
            np.asarray(filtered_data, dtype=float)[np.newaxis], edge,
            self.ar_order, horizon)[0]

        # the forecast always continues one edge past the estimated sample,
        # which keeps the Hilbert transform's own edge effect away from it
        analytic_signal = signal.hilbert(full_data)
        return float(np.angle(analytic_signal[-edge], deg=True) % 360)

    def predict(self,
                data: npt.ArrayLike,
                target_phase: Union[float, int],
                tolerance: Union[float, int] = 5) -> PredictionResult:
        '''
        Predict whether the phase at the current time matches the target phase

        Parameters
        -----------
        data : np.ndarray[float] | list[float]
            The (n_samples,) array containing the unfiltered EEG data in the
            current window
        target_phase : float | int
            The phase in degrees that the current phase should match
        tolerance : float | int
            The tolerance between the current phase and target phase. The
            current phase has to be within `tolerance` degrees of the target
            phase for ``is_at_target`` to be True

        Returns
        --------
        prediction : PredictionResult
            The estimated ``phase`` and whether it ``is_at_target``. Truthy
            when it is. ``samples_until_target`` is None, since PHASTIMATE
            only estimates the current phase
        '''
        target_phase, tolerance = self._check_prediction_args(
            target_phase, tolerance)

        return self._prediction(self.estimate_phase(data), target_phase,
                                tolerance)
