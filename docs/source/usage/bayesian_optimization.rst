Bayesian optimization of PHASTIMATE
=====================================

Two parameters of :py:class:`EEGPhasePy.estimators.PHASTIMATE` have a large
influence on phase estimation accuracy: ``window_edge`` and ``ar_order``.
The optimal values are signal-dependent, so EEGPhasePy provides a built-in
optimizer to tune them automatically from a short resting-state recording.

What the parameters control
-----------------------------

``window_edge`` (milliseconds)
    After the real-time filter is applied to the current window, the last
    ``window_edge`` ms of the filtered output are discarded before the AR
    model extrapolates. A larger value protects against filter ringing at
    the cost of requiring a longer AR forecast, which accumulates more error.
    The optimizer searches 5–60 ms by default (capped at window_len / 8).
    Change the range with ``edge_bounds``.

``ar_order``
    The number of past samples the autoregressive model uses when
    extrapolating beyond the window edge. Higher orders can capture more
    complex spectral structure but risk over-fitting to noise. The optimizer
    searches from 1 up to 10 % of the sampling rate (capped so the order always
    fits in the window). Change the range with ``ar_order_bounds``.

When to use optimization
--------------------------

Default parameters work reasonably well for standard mu/alpha bands (8–12 Hz)
with typical signal quality. Consider running optimization when:

- You observe high inter-individual variability in phase accuracy across
  participants.
- You are working with a frequency band that is less commonly studied, where
  default parameters may not be well matched to the spectral properties of
  the signal.
- You have resting-state data available and want to squeeze out additional
  accuracy before the main experiment.

How Bayesian optimization works here
--------------------------------------

Bayesian optimization builds a Gaussian process surrogate of the accuracy
surface over the ``(window_edge, ar_order)`` search space. After a small
number of random initial evaluations it uses the surrogate to decide which
point to evaluate next, balancing exploration (regions with high uncertainty)
against exploitation (regions already known to be good). This makes it
particularly sample-efficient: it reaches a near-optimal solution with far
fewer fitness evaluations than a grid search.

Each evaluation fits an AR model with the candidate parameters and scores it
against the ground-truth phase from the training data. By default the
optimizer runs 10 random initial evaluations (``init_points``) followed by 90
directed iterations (``n_iter``), then sets ``window_edge`` and ``ar_order`` on
the :py:class:`~EEGPhasePy.estimators.PHASTIMATE` instance in-place.
``random_state`` makes a run reproducible.

Installation
-------------

The optimizers need two optional dependencies:

.. code-block:: bash

   pip install "eegphasepy[optimize]"

Objective and validation
-------------------------

Both optimizers use the same search space, pseudo-real-time simulation and
objective, so their results are directly comparable. Each candidate is scored
on a simulation that slides a ``window_len`` window over the data in steps of
``step`` ms (20 ms by default):

- ``objective="phase_error"`` (default) compares the estimated phase of every
  window with the ground-truth phase and scores
  ``1 - mean absolute circular error / 180°``. It uses every window, so it is
  smooth and much less noisy. It does not depend on a target phase.
- ``objective="trigger_accuracy"`` replays a phase-triggered experiment: a
  trigger fires when the estimate is within ``tolerance`` degrees of
  ``target_phase``, and the score is the accuracy of the triggered phases.
  Candidates with fewer than ``min_triggers`` triggers score 0. Use it to tune
  for a specific phase, such as troughs (``target_phase=180``), with a small
  ``step``.

Pass ``validation_split`` (for example 0.25) to hold out the end of the data
from the search. The returned ``validation_score`` is then an unbiased
estimate for the chosen parameters, unlike ``score``, which is measured on
the data used to pick them.

Candidates are scored without modifying the estimator. Only the best pair is
assigned, once the search finishes, so an interrupted run leaves the estimator
unchanged. Progress is reported through Python's ``logging`` module; enable
it with ``logging.basicConfig(level=logging.INFO)``.

Usage
------

Pass your resting-state or training EEG data and specify ``method="bayesian"``:

.. code-block:: python
   :caption: Bayesian optimization of PHASTIMATE

   result = phastimate.optimize_parameters(
       resting_data, method="bayesian", validation_split=0.25, random_state=0)

   # Inspect the tuned parameters
   print(f"window_edge: {phastimate.window_edge} ms")
   print(f"ar_order:    {phastimate.ar_order}")
   print(f"score: {result['score']:.3f}, validation: {result['validation_score']:.3f}")

``optimize_parameters`` updates the instance in-place — subsequent calls to
:py:meth:`~EEGPhasePy.estimators.PHASTIMATE.predict` will use the tuned values
automatically. The data passed in should be the same channel and frequency band
you intend to run phase estimation on.

.. minigallery:: ../examples/ar-bayesian-*
