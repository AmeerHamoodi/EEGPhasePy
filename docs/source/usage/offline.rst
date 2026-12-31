Phase of open-loop TMS-EEG trials
==================================

In an open-loop study the pulses are not timed to the EEG, so every trial lands at a random phase. :mod:`EEGPhasePy.offline` estimates that
phase afterwards. :func:`~EEGPhasePy.offline.add_phase_metadata` takes an :class:`mne.Epochs` object with the pulse at time 0 and returns a
copy with the phase of every trial in ``epochs.metadata``, along with an estimate of how accurate those phases are.

It needs MNE and pandas:

.. code-block:: bash

   pip install "eegphasepy[mne]"

Why not filter the recording and read off the phase?
-----------------------------------------------------
A zero-phase filter uses data on both sides of each sample, so near a pulse it mixes the artifact and the evoked response into the pre-pulse
phase. Those are time-locked to the pulse, which makes random phases look consistent: in a simulation with random true phases, a 100 µV decay
artifact gave a resultant length of 0.7, and a 1 mV artifact nearly 1. For this reason the ``*_from_triggers`` methods should not be used on trials with a pulse artifact.

``add_phase_metadata`` removes everything at or after the pulse *before* any filter runs. :class:`~EEGPhasePy.estimators.PHASTIMATE`
:cite:p:`Zrenner2020-zb` then forecasts the phase at the pulse from what is left.

Preparing the epochs
---------------------
.. warning::

   **Epoch before filtering, and do not resample or detrend across the pulse.** In simulation, a 1–45 Hz filter applied before epoching gave
   random phases a resultant length of 0.7 with a 100 µV artifact and 0.98 with a 1 mV artifact. The function warns when the phases at the
   pulses are clustered, but it cannot detect every such step.

* **Start the epochs at least 1.6 s before the pulse** (``tmin=-1.6``). Estimating 8–13 Hz phase needs 1.0 s of data, and estimating its
  accuracy needs 1.5 s. Shorter epochs still get a phase, but no accuracy unless you pass rest EEG.
* **Set** ``gap`` **to cover any interpolated samples before the pulse.** If the pulse was cut out and interpolated from −5 to +10 ms, the
  samples from −5 ms on contain post-pulse signal, so use ``gap=0.005``. In simulation, a 100 µV artifact interpolated this way lowered the
  accuracy from 87% to 77% with ``gap=0``, and had no effect with ``gap=0.005``. The reported accuracy does not reveal this problem, because
  it is measured well before the pulse.
* The sampling rate must be a whole number of Hz.

Usage
------
.. code-block:: python

   import mne
   from EEGPhasePy.offline import add_phase_metadata

   epochs = mne.Epochs(raw, events, tmin=-1.6, tmax=0.5, baseline=None, preload=True)

   epochs, result = add_phase_metadata(
       epochs, channel='C3', neighbors='hjorth', band=(8, 13),
       features=['phase', 'phase_bin', 'log_power'], gap=0.005)

   print(f'{result.accuracy:.0%} accurate over {result.n_validation} pseudo-pulses')
   print(epochs.metadata.head())

``neighbors='hjorth'`` subtracts the mean of four surrounding channels: the published montage for C3 and C4 if the recording has it, otherwise
the four nearest EEG channels (see :doc:`spatial_filtering`). The metadata can then be used like any other:

.. code-block:: python

   # TEPs: select trials by phase
   epochs["phase_bin == 'trough'"].average()

   # MEPs: join a table indexed by original event number
   df = epochs.metadata.join(mep_table)

   # a second channel or band: use a prefix so the columns do not clash
   epochs, result_c4 = add_phase_metadata(
       epochs, channel='C4', neighbors='hjorth', prefix='c4_')

   # estimate on minimally processed epochs, write to the cleaned ones
   clean, result = add_phase_metadata(epochs_minimal, channel='C3', apply_to=epochs_clean)

``apply_to`` matches trials by their original event number, so the two sets can have different trials rejected and different sampling rates.

.. note::

   Join MEP tables **before** :func:`mne.concatenate_epochs`, which offsets the event numbers.

No trial is ever dropped. If the phase of a trial cannot be estimated, its features are missing and ``phase_status`` says why.

Is the phase accurate enough?
------------------------------
The true phase at a real pulse is unknown, because it can only be measured with data from both sides of it. Accuracy is therefore estimated at
pseudo-pulses in data without stimulation: by default one in the pre-pulse data of every epoch, or one every 2 s of a rest recording passed as
``validation=raw_rest``. Rest EEG must be free of pulses and bad segments; annotations are not inspected.

* ``result.accuracy`` is 1 for perfect and 0.5 for random estimates. Below 60% the function warns, but it never excludes a recording: decide
  on an exclusion criterion before looking at the outcome
* ``result.mean_error`` is the bias in degrees and ``result.std_error`` the spread of the errors
* ``result.bin_accuracy`` is the share of trials placed in the correct bin

.. important::

   **Bin labels are less reliable than accuracy suggests.** In simulation, 80% accuracy put only about 60% of trials in the correct one of four
   bins. Report ``bin_accuracy`` and the number of trials per bin, and prefer ``phase_sincos`` for regression: it adds ``phase_cos`` and
   ``phase_sin``, which use every trial and have no bin edges.

A 2026 preprint :cite:p:`Kirchhoff2026-peap` reports systematic biases in PHASTIMATE's phase estimates, with rising and falling phases
over-represented. The same bias appears here: on three resting recordings, 64–68% of pseudo-pulses were labelled rising or falling, although
their true phases were spread evenly. Unequal trial counts per bin can therefore come from the method rather than the brain. Compare the distributions of
``result.validation_estimated`` and ``result.validation_true`` to see whether this affects your data.

Frequency bands
----------------
The settings were chosen for the 8–13 Hz band. Their lengths follow the low edge of the band, and the order of the autoregressive model follows
the sampling rate, so that it always spans 40 ms.

* **Alpha/mu (8–13 Hz)** reached 70–79% on C3, O1 and Pz of two resting recordings at 2048 Hz
* **Theta (4–8 Hz)** reached 68–72% on the same recordings, but needs longer epochs: 2 s to estimate and 3 s to validate
* **Beta (13–30 Hz) is not recommended.** It reached only 59–66%, because the 60 ms removed from each end of the window is more than a beta cycle
* **Narrow bands** cannot be resolved by the short filter: 9–11 Hz becomes about 7–13 Hz. The function warns with the actual range

Example
--------
.. minigallery:: ../examples/open-loop-tms-eeg.py
