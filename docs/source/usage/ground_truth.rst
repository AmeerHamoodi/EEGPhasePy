Ground truth definitions
=========================

Every estimator is fitted and evaluated against a "ground-truth" phase. By default that is the phase of the recording after a zero-phase
``ground_truth_filter`` and a Hilbert transform. But the true phase of an EEG oscillation is not uniquely defined, and depends on the filter
chosen :cite:p:`Zrenner2020-zb`. Two estimators can rank differently depending on the ground-truth filter.

To make results less dependent on one filter, pass an ensemble of filters as ``ground_truth_filter``:

.. code-block:: python

   import scipy.signal as signal
   from EEGPhasePy.estimators import PHASTIMATE
   from EEGPhasePy.ground_truth import EnsembleGroundTruth

   ground_truth = EnsembleGroundTruth([
       signal.firwin(order, band, fs=fs, pass_zero=False)
       for order in (250, 500, 1000)
       for band in ([8, 12], [7, 13])
   ] + [signal.butter(4, [8, 12], btype='bandpass', fs=fs, output='sos')])

   phastimate = PHASTIMATE(rt_filter, ground_truth, fs)

The ensemble's analytic signal is the mean of each filter's analytic signal, so its phase is the amplitude-weighted circular mean of the
filters' phases. Pass ``weights`` to weight filters unequally.

Any callable works as a ground truth, for example one based on a different decomposition. It takes the raw (n_samples,) recording and returns
either the ground-truth filtered signal (real) or its analytic signal (complex), one value per sample. Give it a ``margin`` attribute, the
number of samples at each end distorted by edge effects, so ``EPN.fit`` can skip them:

.. code-block:: python

   def my_ground_truth(data):
       return signal.hilbert(my_filter(data))

   my_ground_truth.margin = 500
