'''
Phase of open-loop TMS-EEG trials
=================================
'''

# %% [markdown]
# In an open-loop TMS-EEG study the pulses land at random phases of the ongoing
# rhythm. This example adds the phase of every trial to the metadata of an
# `mne.Epochs` object with `EEGPhasePy.offline.add_phase_metadata`, checks how
# accurate it is, and relates it to the motor evoked potential (MEP).
#
# The data are simulated, so the true phase is known: a 10 Hz rhythm at C3 in
# 1/f noise, 200 pulses with a decaying 100 µV artifact, and MEPs that are
# larger in the trough of the rhythm.

# %%
import matplotlib.pyplot as plt
import mne
import numpy as np
import scipy.signal as signal

from EEGPhasePy import stats, viz
from EEGPhasePy.offline import add_phase_metadata

mne.set_log_level('warning')
rng = np.random.default_rng(0)

fs = 1000
n_trials = 200
ch_names = ['C3', 'FC1', 'FC5', 'CP1', 'CP5']
pulses = 3 * fs + np.cumsum(rng.integers(int(2.5 * fs), 3 * fs, n_trials))
n_samples = pulses[-1] + 3 * fs


def colored_noise(gain):
    '''Noise whose amplitude spectrum follows ``gain(frequencies)``'''
    frequencies = np.fft.rfftfreq(n_samples, 1 / fs)
    spectrum = np.fft.rfft(rng.normal(size=n_samples))
    spectrum[0] = 0
    spectrum[1:] *= gain(frequencies[1:])
    noise = np.fft.irfft(spectrum, n_samples)
    return noise / noise.std()


# the rhythm waxes and wanes, as filtered noise does
rhythm = colored_noise(lambda f: np.exp(-0.5 * ((f - 10) / 0.7) ** 2))
true_phase = np.angle(signal.hilbert(rhythm), deg=True)[pulses] % 360

eeg = np.array([6 * colored_noise(lambda f: f ** -0.5) for _ in ch_names])
eeg[0] += 8 * rhythm

artifact = 100 * np.exp(-np.arange(300) / (0.03 * fs))
for pulse in pulses:
    eeg[0, pulse:pulse + 300] += artifact

mep = np.exp(0.4 * np.cos(np.deg2rad(true_phase - 180)) +
             rng.normal(0, 0.5, n_trials))  # mV

# %% [markdown]
# Cut the epochs before any filtering, starting at least 1.6 s before the pulse.
# The pulse itself is at time 0. Everything from there on is removed before the
# phase is estimated.

# %%
info = mne.create_info(ch_names, fs, 'eeg')
raw = mne.io.RawArray(eeg * 1e-6, info)  # MNE stores volts
events = np.column_stack([pulses, np.zeros(n_trials, int),
                          np.ones(n_trials, int)])
epochs = mne.Epochs(raw, events, tmin=-1.6, tmax=0.5, baseline=None,
                    preload=True)

epochs, result = add_phase_metadata(
    epochs, channel='C3', neighbors='hjorth',
    features=['phase', 'phase_sincos', 'phase_bin', 'log_power'])

epochs.metadata.head()

# %% [markdown]
# The accuracy is estimated at pseudo-pulses in the pre-pulse data, where the
# phase can be measured. In a simulation it can be compared with the accuracy at
# the real pulses.

# %%
real_error = stats.mean_angular_error(result.phase, true_phase)
print(f'Estimated accuracy: {result.accuracy:.0%} '
      f'({result.n_validation} pseudo-pulses)')
print(f'Actual accuracy at the pulses: {1 - real_error / 180:.0%}')
print(f'Trials in the correct one of four bins: {result.bin_accuracy:.0%}')
print(epochs.metadata['phase_bin'].value_counts())

# %% [markdown]
# Pulses of an open-loop study should be spread around the whole cycle.

# %%
viz.plot_polar_histogram(np.deg2rad(result.phase))
plt.show()

# %% [markdown]
# Filtering the continuous recording first gives a very different picture. The
# artifact leaks into the pre-pulse data, so the phases cluster although the
# pulses were random. `add_phase_metadata` warns about it.

# %%
filtered = mne.Epochs(raw.copy().filter(1, 45), events, tmin=-1.6, tmax=0.5,
                      baseline=None, preload=True)
_, leaked = add_phase_metadata(filtered, channel='C3', neighbors='hjorth')
print('Resultant length, epoched first: '
      f'{stats.resultant_vector_length(result.phase):.2f}')
print('Resultant length, filtered first: '
      f'{stats.resultant_vector_length(leaked.phase):.2f}')

viz.plot_polar_histogram(np.deg2rad(leaked.phase))
plt.show()

# %% [markdown]
# Relate the phase to the MEPs. A regression on the cosine and sine of the phase
# uses every trial and has no bin edges. MEP tables are joined by the original
# event number, so they still match after trials have been rejected.

# %%
trials = epochs.metadata.assign(log_mep=np.log(mep))
design = np.column_stack([np.ones(n_trials), trials['phase_cos'],
                          trials['phase_sin']])
intercept, cosine, sine = np.linalg.lstsq(design, trials['log_mep'],
                                          rcond=None)[0]
preferred = np.rad2deg(np.arctan2(sine, cosine)) % 360
print(f'MEPs are largest at {preferred:.0f} degrees (simulated: 180)')

grid = np.arange(0, 361, 5)
fig, ax = plt.subplots()
ax.scatter(trials['phase'], trials['log_mep'], s=10, alpha=0.5,
           label='Trials')
ax.plot(grid, intercept + cosine * np.cos(np.deg2rad(grid)) +
        sine * np.sin(np.deg2rad(grid)), color='black', label='Fit')
ax.set(xlabel='Phase at the pulse (degrees)', ylabel='log MEP (mV)',
       xticks=[0, 90, 180, 270, 360])
ax.legend()
plt.show()
