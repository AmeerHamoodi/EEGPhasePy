Spatial filtering
==================

Every estimator works on a single channel. Phase-triggered stimulation, however, usually targets a spatially filtered signal: for the
motor-cortex mu rhythm, :cite:t:`Zrenner2018-hh` used a Hjorth (nearest-neighbour Laplacian) montage centred on C3, i.e. C3 minus the mean of
FC1, FC5, CP1 and CP5. :mod:`EEGPhasePy.spatial` builds that signal from multichannel data:

.. code-block:: python

   import mne
   from EEGPhasePy.estimators import ETP
   from EEGPhasePy.spatial import hjorth_laplacian
   from EEGPhasePy.simulation import simulate

   raw = mne.io.read_raw(...)  # resting-state recording
   fs = raw.info['sfreq']      # a float; estimators accept integer-valued floats

   # default neighbours for C3 and C4 are in EEGPhasePy.spatial.HJORTH_NEIGHBORS
   c3_hjorth = hjorth_laplacian(raw.get_data() * 1e6, 'C3', ch_names=raw.ch_names)

   etp = ETP(rt_filter, gt_filter, fs).fit(c3_hjorth[:split], min_ipi=int(fs / 12))
   result = simulate(etp, c3_hjorth[split:], target_phase=0, refractory=int(2 * fs))

Apply the same spatial filter to the training data, to every real-time window and to the recording the triggers are analysed on. In a live
loop, keep a multichannel rolling buffer and apply the weights from :func:`~EEGPhasePy.spatial.hjorth_weights` to it before calling
``predict``. A dot product with a fixed weight vector costs far less than the phase estimate itself:

.. code-block:: python

   from EEGPhasePy.spatial import apply_spatial_filter, hjorth_weights

   weights = hjorth_weights(len(ch_names), 'C3', ch_names=ch_names)
   window = apply_spatial_filter(buffer, weights)  # buffer: (n_channels, n_samples)
   prediction = etp.predict(window, target_phase=0)

For a channel without default neighbours, :func:`~EEGPhasePy.spatial.nearest_neighbors` finds the closest electrodes from their positions:

.. code-block:: python

   from EEGPhasePy.spatial import nearest_neighbors

   positions = np.array([ch['loc'][:3] for ch in raw.info['chs']])
   pz = raw.ch_names.index('Pz')
   pz_hjorth = hjorth_laplacian(raw.get_data() * 1e6, pz, nearest_neighbors(positions, pz))

Other montages, such as a common average reference or a beamformer, are a weight vector too: pass your own weights to
:func:`~EEGPhasePy.spatial.apply_spatial_filter`.
