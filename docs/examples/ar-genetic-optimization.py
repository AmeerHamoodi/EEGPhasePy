'''
Genetic optimization of PHASTIMATE parameters
================================================
'''


# %% [markdown]
# It may be ideal in certain circumstances to systematically optimize the parameters involved in the PHASTIMATE toolbox. For instance, you may be dealing with a population known to contain a large degree of inter-individual variability in the SNR of your target frequency band. Thus, the PHASTIMATE parameters that work for one individual may not work well for another. You can optimize the `window_edge` and `ar_order` parameters of PHASTIMATE to tailor the algorithm on an inter-individual basis.
#
# A brief explanation of each parameter: `window_edge` is the number of milliseconds of signal to remove after bandpass filtering. If you are using higher order filters, there will be greater edge effects and as a result more signal will need to be removed, hence a larger `window_edge` would be necessary,
# :cite:t:`Zrenner2020-zb` showed that adjusting `window_edge` can improve performance of EEG phase estimation on a participant-by-participant basis, which is why the study implemented genetic optimization of `window_edge`.
#
# In addition to `window_edge`, `ar_order` is also optimized for. `ar_order` indicates the number of samples the Yule-Walker autoregression should use to forward forecast the next 128ms of data. Higher `ar_order` increases the "historical dependence" of autoregression as more previous points are taken into account. Importantly, higher `ar_order` is more computationally expensive and as a result it does slow down model performance, but it also can increase accuracy of phase estimation Zrenner2020-zb
#
# Below we showcase how PHASTIMATE-style genetic optimization can be done in EEGPhasePy. If you use this algorithm please cite PyGAD (https://link.springer.com/article/10.1007/s11042-023-17167-y)

# %%
from EEGPhasePy.estimators import PHASTIMATE
import logging
import sys
import numpy as np
import scipy.signal as signal

sys.path.append("../../..")

# optimize_parameters reports progress through Python's logging module
logging.basicConfig(level=logging.INFO, format="%(message)s")


# %% [markdown]
# Generate the simulated training and testing EEG data. We use 30 s of training data to keep this
# example fast; a few minutes of resting-state EEG is more typical in practice.

# %%
rng = np.random.default_rng(0)

fs = 2000
training_time = np.arange(0, 30, 1/fs)
testing_time = np.arange(0, 90, 1/fs)

training_signal = np.sin(2 * np.pi * 10 * training_time) + \
    rng.normal(0, 2, len(training_time))
testing_signal = np.sin(2 * np.pi * 10 * testing_time) + \
    rng.normal(0, 2, len(testing_time))

# %% [markdown]
# Define the real-time and ground-truth alpha bandpass filters.
#
# The real-time filter should be lower order since it will be applied to a window with fewer samples than the ground truth filter. The ground truth filter is what will be used to extract the phase for phase stats (i.e. accuracy, mean and std of phase) as well as to generate the polar histogram and trigger waveform plots

# %%
rt_filter = signal.firwin(120, [8, 12], fs=fs, pass_zero=False)
gt_filter = signal.firwin(300, [8, 12], fs=fs, pass_zero=False)

# %% [markdown]
#  .. note::
#    Filter order of `rt_filter` significantly affect the accuracy of phase estimation done in real-time or pseudo-real time. Higher order filters result in greater edge effects (resulting in less of the signal being usable for autoregression) but can result in much cleaner signals. It's important to balance between the two, which is why optimization of parameters on a participant-by-participant basis can be important in some cases.
#    The filter order of `gt_filter` is important in offline cases (i.e. when analyzing previously collected phase-triggered data).

# %% [markdown]
# Next, we will instantiate PHASTIMATE.

# %%
phastimate = PHASTIMATE(rt_filter, gt_filter, fs)

# %% [markdown]
# Now we will run the genetic optimization algorithm using the `optimize_parameters` method with the `method` argument set to
# ``"genetic"``. Once the search finishes, it sets `window_edge` and `ar_order` to the best values found and returns a summary.
#
# Both optimizers share the same search space, simulation and objective, so their results are
# directly comparable. By default ``window_edge`` is searched from 5 ms to min(60 ms, ``window_len`` / 8)
# and ``ar_order`` from 1 to min(10 % of ``sampling_rate``, the samples left after removing the largest edge, minus 1).
# Both ranges can be changed with ``edge_bounds`` and ``ar_order_bounds``.
#
# By default each candidate is scored with ``objective="phase_error"``: the phase is estimated at every
# step of a pseudo-real-time simulation (every 20 ms by default) and compared with the ground-truth
# phase, giving ``1 - mean absolute circular error / 180°`` (1 is perfect, 0.5 is chance). Because every
# window counts, this is much less noisy than scoring only the windows that trigger. To tune for a
# specific target phase instead, use ``objective="trigger_accuracy"`` with ``target_phase`` (in degrees).
#
# ``validation_split=0.25`` holds out the last quarter of the training data. The search never sees it, so
# ``validation_score`` is an unbiased estimate of how well the chosen parameters generalize, unlike
# ``score``, which is measured on the data used to pick them.

# %% [markdown]
# .. note::
#    The defaults (``sol_per_pop=10``, ``num_generations=10``) score about 100 candidates, the same budget as the
#    Bayesian defaults. Each evaluation simulates the whole recording, so a full run takes a few minutes on a few
#    minutes of data. To keep the documentation build fast, this example uses a smaller population and fewer
#    generations; ``random_state`` makes the run reproducible.

# %%
result = phastimate.optimize_parameters(
    training_signal, 'genetic',
    validation_split=0.25,
    sol_per_pop=6, num_generations=5,
    random_state=0)
print(result)

# %% [markdown]
# The best score is well above chance (0.5), and the validation score is close to it, so the chosen
# parameters are not just fitted to noise in the search data. On this simulated signal the score surface is
# flat near its optimum (many ``window_edge``/``ar_order`` pairs score 0.92-0.93), so the initial population
# already contains a near-optimal candidate and the best score can plateau from the first generation. On real
# EEG, where the surface is less forgiving, later generations matter more.
#
# Earlier versions of this example scored only the few windows that happened to trigger, with a population of 5.
# The best accuracy then stayed near chance (about 0.58) in every generation, because that objective is too
# noisy for a small population to make progress. The ``phase_error`` objective, which scores every window, fixes that.
#
# Finally, we use the optimized estimator in a pseudo-real-time simulation on separate testing data.

# %%
window_i = 2*fs
window_len = int(0.5*fs)
window_step = int(0.06*fs)  # using a step of 60 ms
isi = int(2*fs)  # minimum inter-stimulus interval of 2 s
isi_jitter = int(0.1*fs)  # random 0-100 ms ISI jitter, as in real experiments

triggers = []

while window_i + window_len < len(testing_signal):
    window = testing_signal[window_i:window_i + window_len]

    if phastimate.predict(window, 0, 15):
        triggers.append(window_i + window_len)
        # refractory period: the next window ends one ISI after the trigger
        window_i += isi + rng.integers(0, isi_jitter)
        continue

    window_i += window_step

print("Accuracy on the testing signal:",
      phastimate.phase_accuracy_from_triggers(testing_signal, triggers, 0))

polar_hist_fig = phastimate.polar_histogram_from_triggers(
    testing_signal, triggers)
waveform_fig = phastimate.plot_mean_std_waveform_from_triggers(
    testing_signal, triggers, tmin=0.1, tmax=0.1)
