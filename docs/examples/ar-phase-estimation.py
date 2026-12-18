'''
Alpha phase estimation using PHASTIMATE
================================================
'''


# %%
from EEGPhasePy.estimators import PHASTIMATE
from EEGPhasePy.simulation import simulate
import sys
import numpy as np
import scipy.signal as signal

sys.path.append("../../..")


# %% [markdown]
# Generate the simulated training and testing EEG data

# %%
rng = np.random.default_rng(0)

fs = 2000
time_data = np.arange(0, 200, 1/fs)

signal_clean = np.sin(2 * np.pi * 10 * time_data)
signal_noisy = signal_clean + rng.normal(0, 2, len(time_data))

# %% [markdown]
# Define the real-time and ground-truth alpha bandpass filters.
#
# The real-time filter should be lower order since it will be applied to a window with fewer samples than the ground truth filter. The ground truth filter is what will be used to extract the phase for phase stats (i.e. accuracy, mean and std of phase) as well as to generate the polar histogram and trigger waveform plots

# %%
rt_filter = signal.firwin(120, [8, 12], fs=fs, pass_zero=False)
gt_filter = signal.firwin(300, [8, 12], fs=fs, pass_zero=False)

# %% [markdown]
# Next, we will instantiate PHASTIMATE.
#
# Unlike ETP, PHASTIMATE doesn't necessarily require training data. With the right parameters
# it can work out of the box. However, you may benefit from optimizing the `window_edge` and `ar_order` parameters in the class, especially
# when there is a variability in SNR across participants.

# %%
phastimate = PHASTIMATE(rt_filter, gt_filter, fs, window_edge=35, ar_order=15)

# %% [markdown]
# Now, we will run a pseudo-real-time simulation using the testing signal with `EEGPhasePy.simulation.simulate`, which passes each
# window to the `predict` method of the `phastimate` object. `predict` returns a `PredictionResult` whose `is_at_target` says whether the
# current phase is your target phase. A tolerance value may also be passed in. By default tolerance is 5 degrees. Tolerance indicates how
# close the current phase must be to the target phase for `is_at_target` to be `True`. If you are finding that the time between phases being identified is too long you can try increasing tolerance. It is important to note that higher tolerance values will naturally reduce accuracy of this model.
# Additionally, you may not want to use this model if your amplifier has a low packet send rate. The original paper implementing AR phase estimation in real-time had a packet send rate of 500 Hz. At lower rates
# the model has fewer attempts to detect the target phase and as a result the experimenter will have less control over the inter-stimulus interval.

# %%


def run_phastimate_sim(target_phase, tolerance, accuracy_target, tmin=0.1, tmax=0.1):
    # a new window every 60 ms and a 2 s minimum inter-stimulus interval,
    # with a random 0-100 ms jitter on the ISI as in real experiments (see the
    # note at the end of this example for why it matters here)
    result = simulate(phastimate, signal_noisy, target_phase,
                      tolerance=tolerance,
                      packet_size=int(0.06*fs),
                      refractory=int(2*fs),
                      refractory_jitter=int(0.1*fs),
                      start=2*fs + int(0.5*fs),
                      random_state=rng)
    triggers = result.triggers

    polar_hist_fig = phastimate.polar_histogram_from_triggers(
        signal_noisy, triggers)
    waveform_fig = phastimate.plot_mean_std_waveform_from_triggers(
        signal_noisy, triggers, tmin=tmin, tmax=tmax)

    phase_standard_deviation = phastimate.std_phase_from_triggers(
        signal_noisy, triggers, degree=True)
    phase_mean = phastimate.mean_phase_from_triggers(
        signal_noisy, triggers, degree=True)
    accuracy = phastimate.phase_accuracy_from_triggers(
        signal_noisy, triggers, accuracy_target)

    print("Mean phase: " + str(phase_mean))
    print("Std phase: " + str(phase_standard_deviation))
    print("Accuracy: " + str(100*accuracy))

    return polar_hist_fig, waveform_fig


# %% [markdown]
# All estimators in EEGPhasePy contain a ``predict`` method that takes the unfiltered
# sliding window data as an argument. With PHASTIMATE, ``predict(...).is_at_target`` is ``True``
# when the current phase matches the target phase within the given tolerance. We target
# alpha peaks first (``target_phase = 0``).

# %%
polar_hist_fig, waveform_fig = run_phastimate_sim(
    target_phase=0, tolerance=15, accuracy_target=0)

# %% [markdown]
# As with ETP, PHASTIMATE can also quite easily detect different phases simply by
# changing the ``target_phase`` argument (which uses degrees). Below we target the
# alpha rising phase (``target_phase = 270``).

# %%
polar_hist_fig, waveform_fig = run_phastimate_sim(
    target_phase=270, tolerance=2, accuracy_target=270, tmin=0.05, tmax=0.05)

# %% [markdown]
# Similarly, to target troughs we change ``target_phase`` to ``180``.

# %%
polar_hist_fig, waveform_fig = run_phastimate_sim(
    target_phase=180, tolerance=5, accuracy_target=180, tmin=0.05, tmax=0.05)


# %% [markdown]
# .. note::
#    Why jitter the ISI? This simulated alpha is exactly 10 Hz, so a 60 ms step moves the phase
#    by 216° per window and a 2 s ISI is a whole number of cycles. Without jitter, every window
#    after a trigger lands on the same five phases (54°, 126°, 198°, 270° and 342° here), and
#    none of them is a peak or a trough. Triggers then cluster on the nearest grid phase: with a
#    fixed 2 s ISI, trough targeting lands around 192-197° and peak targeting around 350°,
#    while rising-phase targeting (270°, on the grid) looks almost perfect. That offset is an
#    artifact of the simulation, not a bias of the AR model: with the jitter, the mean phase for
#    every target is within sampling error of the target. Real EEG is not perfectly periodic and
#    real experiments jitter the ISI, but keep this in mind when simulating with pure sinusoids.
#
# The mean phase should be close to the target phase. With about 40 triggers and a spread of about 20°, the
# standard error of the mean is about 3°, so differences of up to about 7° can come from sampling alone. A standard deviation between 50-70 degrees appears to be normal based on a range of published literature. Accuracy should be interepreted keeping in mind that 50% indicates completely random phase locking, 0% indicates anti-phase locking and 100% is perfect phase locking.
