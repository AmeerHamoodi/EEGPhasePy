Pseudo-real-time simulation
============================

Before running an experiment, you will usually replay recorded resting-state EEG through an estimator to see how well it would have
targeted the phase. Writing that sliding-window loop by hand is easy to get subtly wrong: using samples the system would not have received
yet, forgetting the delay between a decision and the stimulus, or letting one alpha cycle trigger several times.
:func:`EEGPhasePy.simulation.simulate` does it in one tested place.

A shared interface
-------------------
Every estimator implements the same three methods, so any of them can be passed to ``simulate``:

* ``fit(training_data, ...)`` trains or calibrates the estimator and returns it. PHASTIMATE needs no training, so its ``fit`` only validates
  the data, or tunes ``window_edge`` and ``ar_order`` when given ``method="bayesian"`` or ``method="genetic"``
* ``estimate_phase(window)`` returns the phase in degrees at the sample after the window
* ``predict(window, target_phase, tolerance)`` returns a :class:`~EEGPhasePy.estimators.PredictionResult` with the estimated ``phase``,
  ``is_at_target`` and, for ETP, ``samples_until_target``. A ``PredictionResult`` is truthy when ``is_at_target`` is True

How ``simulate`` works
-----------------------
The recording is delivered in packets of ``packet_size`` samples. After each packet the estimator sees only the most recent ``window_len``
ms received so far, so it can never use future data.

* PHASTIMATE and EPN trigger when the current phase is within ``tolerance`` of the target; the stimulus lands ``latency`` samples later
* ETP schedules the stimulus ``samples_until_target`` samples later. ``simulate`` passes ``latency`` as ``min_samples_to_wait``, so ETP never
  schedules a stimulus sooner than the system can deliver it
* No new stimulus is scheduled until ``refractory`` samples (plus optional random ``refractory_jitter``) after the last one

.. code-block:: python

   from EEGPhasePy.estimators import ETP, PHASTIMATE, EPN
   from EEGPhasePy.simulation import simulate

   estimators = {
       'ETP': ETP(rt_filter, gt_filter, fs).fit(training, min_ipi=int(fs / 12)),
       'PHASTIMATE': PHASTIMATE(rt_filter, gt_filter, fs).fit(training),
       'EPN': EPN(rt_filter, gt_filter, fs).fit(training),
   }

   for name, estimator in estimators.items():
       result = simulate(estimator, testing, target_phase=0, tolerance=10,
                         packet_size=int(0.002 * fs),  # 500 Hz packet rate
                         latency=int(0.005 * fs),      # 5 ms system delay
                         refractory=2 * fs,            # 2 s between stimuli
                         refractory_jitter=int(0.1 * fs), random_state=0)
       stats = estimator.compute_phase_stats(testing, result.triggers, target_phase=0)
       print(name, len(result.triggers), stats['accuracy'], stats['resultant_length'])

``result.triggers`` holds the samples at which stimuli were delivered, ready for any of the ``*_from_triggers`` methods.
``result.decision_samples`` and ``result.estimated_phases`` record when each decision was made and what phase the estimator reported.

Logging and reproducing settings
---------------------------------
``get_params`` returns an estimator's constructor parameters, including any tuned by optimization, and ``set_params`` changes them with the
same validation as the constructor. ``repr(estimator)`` summarises them, so they can be logged with the results:

.. code-block:: python

   print(phastimate)
   # PHASTIMATE(real_time_filter=<FIR, 80 taps>, ground_truth_filter=<FIR, 300 taps>, sampling_rate=500, window_len=500, window_edge=29, ar_order=128)
   params = phastimate.get_params()
   reproduced = PHASTIMATE(**params)
