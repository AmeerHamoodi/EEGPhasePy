Adding an estimator
====================

EEGPhasePy is designed so that new phase estimation algorithms can be added without touching the rest of the library. A new estimator
subclasses :class:`~EEGPhasePy.estimators.Estimator` and inherits its validation, ground truth, statistics, plots, ``get_params`` /
``set_params``, and works with :func:`~EEGPhasePy.simulation.simulate` straight away. This page covers what a new estimator must provide and
what a pull request adding one should contain. See ``CONTRIBUTING.md`` for setting up a development environment.

The base class contract
------------------------
:class:`~EEGPhasePy.estimators.Estimator` is an abstract base class. A subclass must implement three methods:

``fit(self, training_data, ...) -> self``
   Train or calibrate on resting-state EEG and return ``self``. Estimators that need no training still implement it (validate the data and
   return ``self``), so every estimator can be used the same way.

``estimate_phase(self, data) -> float``
   The phase in degrees in [0, 360) at the *current time*: the sample immediately after the last sample of ``data``. 0 is a peak and 180 is
   a trough.

``predict(self, data, target_phase, tolerance=5) -> PredictionResult``
   Compare the current phase with ``target_phase`` and return a :class:`~EEGPhasePy.estimators.PredictionResult`. Estimators that predict
   *when* the target occurs (like ETP) also set ``samples_until_target``, the number of samples after the window; extra arguments such as
   ETP's ``min_samples_to_wait`` must be keyword-only. If ``predict`` accepts ``min_samples_to_wait``,
   :func:`~EEGPhasePy.simulation.simulate` passes the system latency to it.

The constructor must:

* call ``super().__init__(real_time_filter, ground_truth_filter, sampling_rate, window_len, window_edge)`` first, which validates and stores
  the shared parameters
* store every other constructor argument as an attribute **with the same name** (``self.ar_order = ar_order``), because
  ``get_params``, ``set_params`` and ``__repr__`` read parameters by name from the ``__init__`` signature
* not accept ``*args`` or ``**kwargs``, for the same reason

Times are given in milliseconds (``window_len``, ``window_edge``) and converted with ``self._ms_to_samples``. Sample counts such as
``samples_until_target`` are in samples.

Helpers
--------
Use the base-class helpers and the validators in ``EEGPhasePy.utils.check`` rather than writing new ones, so every estimator rejects bad
input the same way, with errors that name the argument (``"<name> must be ..."``).

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Helper
     - Use it to
   * - ``self._check_window(data)``
     - validate a real-time window: a finite, real, 1D numeric array, returned as floats
   * - ``self._check_prediction_args(target_phase, tolerance)``
     - validate ``predict``'s target and tolerance
   * - ``self._prediction(phase, target_phase, tolerance, samples_until_target=None)``
     - build the :class:`~EEGPhasePy.estimators.PredictionResult`, comparing phases circularly
   * - ``self._filter_data(dsp_filter, data)``
     - zero-phase filter with an FIR, (b, a) or second-order-sections filter
   * - ``self._ground_truth_analytic_signal(data)``
     - get the (cached) ground-truth analytic signal of a recording, whatever ``ground_truth_filter`` is (filter, ensemble or callable).
       Fit against this instead of filtering with ``ground_truth_filter`` yourself
   * - ``self._ground_truth_margin()``
     - number of samples at each end of a recording distorted by ground-truth edge effects
   * - ``_check_int(value, name, minimum=None)``
     - integers, including NumPy integers but not booleans
   * - ``_check_real_number(value, name, non_negative=False, positive=False)``
     - finite real scalars, including NumPy floats
   * - ``_check_bool(value, name)``, ``_check_choice(value, name, choices)``
     - flags and string options
   * - ``_check_real_array(value, name, contents, ndim=(1,))``
     - arrays of finite real numbers with the given number of dimensions
   * - ``_check_filter_coefficients(value, name)``
     - filter coefficients, including a stability check for IIR filters

A minimal estimator
--------------------
The skeleton below estimates the phase at the end of the window from the Hilbert transform of the filtered window, extrapolated
``window_edge`` ms forward at a fixed frequency. It is not a good estimator, but it shows every part of the contract:

.. code-block:: python

   import numpy as np
   import scipy.signal as signal

   from EEGPhasePy.estimators import Estimator
   from EEGPhasePy.utils.check import _check_real_array, _check_real_number


   class FixedFrequency(Estimator):
       '''
       Extrapolates the phase from the end of the trimmed window at a fixed
       frequency
       '''

       def __init__(self, real_time_filter, ground_truth_filter, sampling_rate,
                    window_len=500, window_edge=40, frequency=10.0):
           super().__init__(real_time_filter, ground_truth_filter,
                            sampling_rate, window_len, window_edge)
           self.frequency = _check_real_number(frequency, 'frequency',
                                               positive=True)

       def fit(self, training_data):
           # no training needed; validate the data so fit behaves like the
           # other estimators
           _check_real_array(training_data, 'training_data',
                             contents='samples', ndim=(1,))
           return self

       def estimate_phase(self, data):
           window = self._check_window(data)
           edge = self._ms_to_samples(self.window_edge)
           filtered = self._filter_data(self.real_time_filter, window)
           phase = np.angle(signal.hilbert(filtered[:-edge])[-1], deg=True)
           # advance from the last trimmed sample to the current time
           phase += 360 * self.frequency * (edge + 1) / self.sampling_rate
           return float(phase % 360)

       def predict(self, data, target_phase, tolerance=5):
           target_phase, tolerance = self._check_prediction_args(
               target_phase, tolerance)
           return self._prediction(self.estimate_phase(data), target_phase,
                                   tolerance)

Export the class from ``EEGPhasePy/estimators/__init__.py`` and it can be used like any other estimator:

.. code-block:: python

   from EEGPhasePy.simulation import simulate

   estimator = FixedFrequency(rt_filter, gt_filter, fs).fit(training)
   result = simulate(estimator, testing, target_phase=0, tolerance=10,
                     refractory=fs)
   print(estimator, estimator.compute_phase_stats(testing, result.triggers, 0))

Required tests
---------------
Add ``tests/test_<name>_estimator.py`` covering at least:

* **Construction:** valid parameters are stored and returned by ``get_params``; ``type(est)(**est.get_params())`` works; invalid values
  raise ``TypeError`` or ``ValueError`` naming the argument, and NumPy scalars (``np.int64``, ``np.float32``) and an integer-valued float
  ``sampling_rate`` (MNE's ``raw.info['sfreq']``) are accepted
* **Fitting:** ``fit`` returns ``self``; methods that need a fitted model raise a clear ``RuntimeError`` before ``fit``; too-short training
  data raises a ``ValueError`` saying how much is needed
* **Input validation:** ``estimate_phase`` and ``predict`` reject scalars, 2D arrays, strings and non-finite values
* **Conventions:** ``estimate_phase`` returns a float in [0, 360) that refers to the sample after the window (check against the ground-truth
  phase of a simulated sine, e.g. ``np.sin(2 * np.pi * 10 * t)`` plus noise); ``predict`` returns a ``PredictionResult``, handles the wrap
  at 0/360 degrees, and its ``phase`` matches ``estimate_phase``
* **Accuracy:** a pseudo-real-time run with :func:`~EEGPhasePy.simulation.simulate` on simulated alpha reaches a sensible
  ``phase_accuracy_from_triggers`` for several target phases (0, 90, 180, 270). Seed every random generator so the test is deterministic
* **Real data (optional):** tests using the ``resting_state_eeg`` fixture in ``tests/conftest.py`` run locally but are skipped on GitHub
  Actions

Run ``flake8 EEGPhasePy`` and ``pytest`` before opening the pull request.

Documentation
--------------
A new estimator needs:

* a numpy-style class docstring describing the algorithm, every parameter with its unit, and a ``:cite:t:`` citation of the paper it
  implements (add the BibTeX entry to ``docs/source/references.bib``)
* an ``autoclass`` entry in ``docs/source/api.rst`` with ``:members:`` and ``:show-inheritance:``
* a usage page, ``docs/source/usage/<name>.rst``, added to the *Estimators* toctree in ``docs/source/index.rst``, explaining when to use the
  estimator and its parameters, with a short code example
* a gallery example, ``docs/examples/<name>-phase-estimation.py``, on simulated alpha and on the bundled resting-state recording
  (``docs/examples/ds004504_sub-001_O1.npz``), using :func:`~EEGPhasePy.simulation.simulate`
* an entry in the *Features* list of ``README.md``

Build the documentation with warnings as errors before opening the pull request and fix any warnings your change adds
(a warning that an intersphinx inventory could not be fetched is a network problem and can be ignored):

.. code-block:: bash

   pip install -r docs/requirements.txt -e .
   python -m sphinx -W --keep-going -b html docs/source docs/build/html
