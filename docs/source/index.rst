EEGPhasePy documentation
========================

EEGPhasePy is an open-source toolkit for developing real-time EEG phase estimation and analyzing the results of EEG phase estimation results. It includes implementations of common statistics and figures used to quantify EEG phase estimation results. EEGPhasePy also includes implementations of EEG phase estimation algorithms alongside optimizations of parameters of these algorithms to improve their performance on a participant-by-participant basis.

Getting started
----------------
We will walk through getting started with your first real-time EEG phase estimation experiment using EEGPhasePy, including real-time phase estimation and analysis of the outcome of the experiment. To get started, install the package from PyPi by running the command:

.. code-block:: Python
    :caption: Install EEGPhasePy

    pip install eegphasepy

Once you've installed EEGPhasePy, you will need to select the model you're planning to run phase estimation with. Below, we are using the Educated Temporal Prediction (ETP) model :cite:t:`Shirinpour2020-ef`, see :ref:`API Reference <api-estimators>` for the models currently implemented in EEGPhasePy.

The snippets below run as written: they simulate a 10 Hz rhythm in noise in place of your recordings.

.. code-block:: python
   :caption: Set up and fit ETP

   import numpy as np
   import scipy.signal as signal
   from EEGPhasePy.estimators import ETP

   fs = 1000  # sampling rate in Hz

   # 400 s of simulated EEG: replace with your resting-state recording
   rng = np.random.default_rng(0)
   t = np.arange(0, 400, 1 / fs)
   recording = np.sin(2 * np.pi * 10 * t) + rng.normal(0, 1, len(t))
   training_signal, testing_signal = recording[:len(t) // 2], recording[len(t) // 2:]

   rt_filter = signal.firwin(250, [8, 12], fs=fs, pass_zero=False)
   gt_filter = signal.firwin(500, [8, 12], fs=fs, pass_zero=False)

   # window_len is in milliseconds. ETP is fit on windows of this length, so use
   # the same window length in real time
   etp = ETP(rt_filter, gt_filter, fs, window_len=1000)
   etp.fit(training_signal, min_ipi=int(fs / 12))

Pseudo-real-time simulation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before an experiment, replay a recording through the estimator as if it arrived in real time. :func:`~EEGPhasePy.simulation.simulate` only gives the estimator data it would already have received, and accounts for the packet size, the system latency and a minimum inter-stimulus interval (see :doc:`usage/simulation`).

.. code-block:: python
   :caption: Simulate a phase-triggered experiment

   from EEGPhasePy.simulation import simulate

   result = simulate(etp, testing_signal, target_phase=0,
                     packet_size=int(0.01 * fs),  # amplifier sends 10 ms packets
                     latency=int(0.015 * fs),     # 15 ms from sample to stimulus
                     refractory=2 * fs)           # at least 2 s between stimuli
   triggers = result.triggers  # the samples at which stimuli were delivered

Real-time phase estimation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a live experiment your amplifier sends packets of samples at a fixed rate. On each packet you append the new samples to a rolling buffer and run ETP on it. ``predict`` returns a :class:`~EEGPhasePy.estimators.PredictionResult` whose ``samples_until_target`` is the number of samples after the newest sample at which the target phase is expected. It is never negative, and passing ``min_samples_to_wait`` guarantees the target is far enough ahead for your system to reach it in time. Time the stimulus with :func:`time.perf_counter` and :func:`~EEGPhasePy.utils.timing.precise_sleep`, which wakes up with much less jitter than :func:`time.sleep` (see :doc:`usage/realtime` for measuring the delays).

.. code-block:: python
   :caption: Real-time loop: rolling buffer, ETP and trigger timing

   import collections
   import time
   from EEGPhasePy.utils.timing import precise_sleep

   window_samples = int(etp.window_len / 1000 * fs)  # window_len is in ms
   amplifier_delay = 0.010   # s from a sample being recorded to its packet arriving: measure this
   stimulator_delay = 0.002  # s from send_trigger() to the stimulus: measure this
   compute_margin = 0.003    # s allowed for predict() itself
   min_wait = int(np.ceil((amplifier_delay + stimulator_delay + compute_margin) * fs))
   refractory = 2.0          # minimum s between stimuli

   # stand-ins for your hardware: replace with your amplifier's and stimulator's APIs
   packets = iter(np.array_split(testing_signal[:20 * fs], 20 * 100))  # 10 ms packets
   def read_packet():
       return next(packets, None)
   def send_trigger():
       pass

   buffer = collections.deque(maxlen=window_samples)  # auto-drops the oldest samples
   next_allowed = 0.0
   while (packet := read_packet()) is not None:
       received_at = time.perf_counter()
       buffer.extend(packet)
       if len(buffer) < window_samples or received_at < next_allowed:
           continue  # buffer not full yet, or still in the refractory period

       try:
           prediction = etp.predict(np.asarray(buffer), target_phase=0,
                                    min_samples_to_wait=min_wait)
       except RuntimeError:
           continue  # no peak in this window

       # the newest sample was recorded amplifier_delay before it arrived; the
       # target is samples_until_target samples after it
       target_time = received_at - amplifier_delay + prediction.samples_until_target / fs
       delay = target_time - stimulator_delay - time.perf_counter()
       if delay < 0:
           continue  # predict() took longer than compute_margin: skip this target
       precise_sleep(delay)
       send_trigger()
       next_allowed = time.perf_counter() + refractory

While the loop sleeps, the amplifier keeps buffering packets, so they are read as soon as it wakes.

Analysing the output
~~~~~~~~~~~~~~~~~~~~~

In raw EEG, you would typically have trigger markers stored as annotations in your EEG file. EEGPhasePy just needs the sample number each trigger occurs at to analyze the outcome of your phase estimation experiment.

To quantify how well the desired phase was targetted you can use :py:meth:`~EEGPhasePy.estimators.Estimator.mean_phase_from_triggers` and :py:meth:`~EEGPhasePy.estimators.Estimator.std_phase_from_triggers`, which return the circular mean and standard deviation of the phase at each trigger (a std of 50°–70° is typical in published studies). :py:meth:`~EEGPhasePy.estimators.Estimator.phase_accuracy_from_triggers` returns a 0–1 score where 0.5 is chance, 0 is anti-phase, and 1 is perfect locking.

.. code-block:: Python
   :caption: Compute phase statistics

   mean_phase = etp.mean_phase_from_triggers(testing_signal, triggers, degree=True)
   std_phase = etp.std_phase_from_triggers(testing_signal, triggers, degree=True)
   accuracy = etp.phase_accuracy_from_triggers(testing_signal, triggers, 0)

   print(f"Mean phase: {mean_phase:.1f}°  |  Std: {std_phase:.1f}°  |  Accuracy: {accuracy * 100:.1f}%")


.. toctree::
   :caption: Guide
   :maxdepth: 3

   usage/guide
   usage/realtime
   usage/simulation
   usage/spatial_filtering
   usage/ground_truth
   usage/precise_sleep


.. toctree::
   :caption: Estimators
   :maxdepth: 3

   usage/etp
   usage/ar
   usage/epn
   usage/power_threshold


.. toctree::
   :caption: Optimizing
   :maxdepth: 3

   usage/optimization
   usage/bayesian_optimization
   usage/genetic_optimization


.. toctree::
   :caption: Analysis
   :maxdepth: 3

   usage/offline
   usage/plots
   usage/waveform_plots
   usage/polar_histograms
   usage/stats


.. toctree::
   :caption: Development
   :maxdepth: 2

   usage/adding_estimator


.. toctree::
   :caption: Examples
   :maxdepth: 1

   gallery_examples/index


.. toctree::
   :caption: Reference
   :maxdepth: 3

   api

Bibliography
------------------
.. bibliography:: references.bib
    :style: unsrt
    :all: