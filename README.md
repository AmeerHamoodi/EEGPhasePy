# EEGPhasePy

[![Tests](https://github.com/AmeerHamoodi/EEGPhasePy/actions/workflows/lint-and-test.yml/badge.svg)](https://github.com/AmeerHamoodi/EEGPhasePy/actions/workflows/lint-and-test.yml)
[![codecov](https://codecov.io/gh/AmeerHamoodi/EEGPhasePy/branch/master/graph/badge.svg)](https://codecov.io/gh/AmeerHamoodi/EEGPhasePy)
[![PyPI version](https://img.shields.io/pypi/v/eegphasepy)](https://pypi.org/project/eegphasepy/)
[![Python versions](https://img.shields.io/pypi/pyversions/eegphasepy)](https://pypi.org/project/eegphasepy/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)

A toolkit for developing and analyzing real-time and pseudo-real-time EEG phase estimation.

EEGPhasePy includes implementations of various EEG phase estimation algorithms — including Educated Temporal Prediction (ETP), PHASTIMATE (autoregressive) and the EEG Phase Prediction Network (EPN) — alongside offline analysis helpers for evaluating phase estimation experiments. For background on EEG phase estimation and its applications, see [Zrenner & Ziemann (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10881194/). More phase estimators will continue to be added in the future.

## Features

- **ETP** — Educated Temporal Prediction ([Shirinpour et al., 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293904/)): uses average interpeak-interval to determine time to next target phase. Similar accuracy to AR with the added benefit of working well with amplifiers that have low packet send rates.
- **PHASTIMATE** — Autoregressive phase estimator ([Zrenner et al., 2020](https://doi.org/10.1016/j.neuroimage.2020.116761)): uses an AR model to compensate for filter edge effects and extracts instantaneous phase via the Hilbert transform. Estimates ongoing phase rather than predicting.
- **EPN** — EEG Phase Prediction Network ([Liu et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11876478/)): a small neural network trained on each participant's resting-state EEG that maps a raw EEG window directly to the current phase. Implemented in NumPy, so no deep learning framework is required.
- **Parameter optimization** — Bayesian and genetic optimization (via `bayesian-optimization` and `PyGAD`, installed with `pip install "eegphasepy[optimize]"`) over AR order and window edge for PHASTIMATE. Improve accuracy of the AR model on a participant-by-participant basis.
- **Visualization** — Polar phase histograms, average ± std pre/post-trigger waveforms, and trigger-locked voltage topographies via `matplotlib`.
- **Pseudo-real-time simulation** — replay a recording through any estimator with realistic packet sizes, latency and inter-stimulus intervals.
- **Offline phase of open-loop TMS-EEG trials** — add the pre-pulse phase of every trial to the metadata of an `mne.Epochs` object, with an estimate of its accuracy and without leaking the pulse artifact into the phase (installed with `pip install "eegphasepy[mne]"`).
- **Circular statistics** — resultant vector length (PLV), Rayleigh test, V-test and bootstrap confidence intervals for the phase at the triggers.
- Supports Python 3.10–3.14.

## Documentation

Full documentation including API reference, usage guides, and examples is available at [eegphasepy.readthedocs.io](https://eegphasepy.readthedocs.io).

### Table of contents

| Section        | Pages                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Guide**      | [What is EEG phase estimation?](https://eegphasepy.readthedocs.io/en/latest/usage/guide.html) · [Real-time phase estimation](https://eegphasepy.readthedocs.io/en/latest/usage/realtime.html)                                                                                                                                                                                             |
| **Models**     | [ETP-based phase estimation](https://eegphasepy.readthedocs.io/en/latest/usage/etp.html) · [Autoregressive phase estimation](https://eegphasepy.readthedocs.io/en/latest/usage/ar.html) · [EPN-based phase estimation](https://eegphasepy.readthedocs.io/en/latest/usage/epn.html)                                                                                                        |
| **Optimizing** | [Bayesian optimization of PHASTIMATE](https://eegphasepy.readthedocs.io/en/latest/usage/bayesian_optimization.html) · [Genetic optimization of PHASTIMATE](https://eegphasepy.readthedocs.io/en/latest/usage/genetic_optimization.html)                                                                                                                                                   |
| **Analysis**   | [Phase of open-loop TMS-EEG trials](https://eegphasepy.readthedocs.io/en/latest/usage/offline.html) · [Waveform plots](https://eegphasepy.readthedocs.io/en/latest/usage/waveform_plots.html) · [Polar histograms](https://eegphasepy.readthedocs.io/en/latest/usage/polar_histograms.html) · [Phase estimation statistics](https://eegphasepy.readthedocs.io/en/latest/usage/stats.html) |
| **Examples**   | [Gallery](https://eegphasepy.readthedocs.io/en/latest/gallery_examples/index.html)                                                                                                                                                                                                                                                                                                        |
| **Reference**  | [API reference](https://eegphasepy.readthedocs.io/en/latest/api.html)                                                                                                                                                                                                                                                                                                                     |

## Installation

```bash
pip install eegphasepy
```

PHASTIMATE parameter optimization (Bayesian and genetic) needs two extra dependencies, installed with:

```bash
pip install "eegphasepy[optimize]"
```

Adding phase to `mne.Epochs` (`EEGPhasePy.offline`) needs MNE and pandas, installed with:

```bash
pip install "eegphasepy[mne]"
```

## Quick start

### Setting up a model

Select the model you plan to run phase estimation with. Below we use ETP; see the [models documentation](https://eegphasepy.readthedocs.io/en/latest/usage/etp.html) for all available estimators. The snippets on this page run as written: they simulate a 10 Hz rhythm in noise in place of your recordings.

```python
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
```

### Pseudo-real-time simulation

Before an experiment, replay a recording through the estimator as if it arrived in real time. `simulate` only gives the estimator data it would already have received, and accounts for the packet size, the system latency and a minimum inter-stimulus interval:

```python
from EEGPhasePy.simulation import simulate

result = simulate(etp, testing_signal, target_phase=0,
                  packet_size=int(0.01 * fs),  # amplifier sends 10 ms packets
                  latency=int(0.015 * fs),     # 15 ms from sample to stimulus
                  refractory=2 * fs)           # at least 2 s between stimuli
triggers = result.triggers  # the samples at which stimuli were delivered
```

### Real-time phase estimation

In a live experiment your amplifier sends packets of samples at a fixed rate. On each packet you append the new samples to a rolling buffer and run ETP on it. `predict` returns a `PredictionResult` whose `samples_until_target` is the number of samples after the newest sample at which the target phase is expected. It is never negative, and passing `min_samples_to_wait` guarantees the target is far enough ahead for your system to reach it in time. Time the stimulus with `time.perf_counter()` and `precise_sleep`, which wakes up with much less jitter than `time.sleep`:

```python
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
```

While the loop sleeps, the amplifier keeps buffering packets, so they are read as soon as it wakes. See [real-time phase estimation](https://eegphasepy.readthedocs.io/en/latest/usage/realtime.html) for measuring these delays.

### Analysing the output

In raw EEG you would typically have trigger markers stored as annotations in your EEG file. EEGPhasePy just needs the sample number each trigger occurs at to analyze the outcome of your phase estimation experiment.

```python
mean_phase = etp.mean_phase_from_triggers(testing_signal, triggers, degree=True)
std_phase  = etp.std_phase_from_triggers(testing_signal, triggers, degree=True)
accuracy   = etp.phase_accuracy_from_triggers(testing_signal, triggers, 0)

print(f"Mean phase: {mean_phase:.1f}°  |  Std: {std_phase:.1f}°  |  Accuracy: {accuracy * 100:.1f}%")
```

`mean_phase_from_triggers` and `std_phase_from_triggers` return the circular mean and standard deviation of the phase at each trigger (a std of 50°–70° is typical in published studies). `phase_accuracy_from_triggers` returns a 0–1 score where 0.5 is chance, 0 is anti-phase, and 1 is perfect locking.

### Visualization

```python
import EEGPhasePy.viz as viz

# Polar histogram of triggered phases
polar_fig = etp.polar_histogram_from_triggers(testing_signal, triggers)

# Average ± std waveform around trigger events
waveform_fig = etp.plot_mean_std_waveform_from_triggers(
    testing_signal, triggers, tmin=0.1, tmax=0.1
)

# Average voltage topography at trigger samples, from a multichannel recording
# (channels × samples) and one 2D position per channel:
# topomap_fig = etp.plot_topomap_from_triggers(
#     multichannel_data, triggers, channel_positions)
```

All plotting methods return a `matplotlib.figure.Figure`. See the [waveform plots](https://eegphasepy.readthedocs.io/en/latest/usage/waveform_plots.html) and [polar histograms](https://eegphasepy.readthedocs.io/en/latest/usage/polar_histograms.html) documentation for color and style customization options.

## Contributing

Contributions are welcome. Please open an issue or pull request on [GitHub](https://github.com/AmeerHamoodi/EEGPhasePy).

## Citation

If you use EEGPhasePy in your research, please cite the package and the underlying algorithm(s) you end up using:

- **ETP**: Shirinpour et al. (2020). _Experimental Evaluation of Methods for Real-Time EEG Phase-Specific Transcranial Magnetic Stimulation_. [PMC8293904](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293904/)
- **PHASTIMATE**: Zrenner et al. (2020). _The shaky ground truth of real-time phase estimation_. NeuroImage, 214, 116761. [doi:10.1016/j.neuroimage.2020.116761](https://doi.org/10.1016/j.neuroimage.2020.116761)
- **EPN**: Liu et al. (2025). _A Novel Real-time Phase Prediction Network in EEG Rhythm_. Neuroscience Bulletin, 41(3), 391–405. [doi:10.1007/s12264-024-01321-z](https://doi.org/10.1007/s12264-024-01321-z)

```bibtex
@software{hamoodi_2026_21854656,
  author       = {Hamoodi, Ameer and
                  Brodbeck, Christian and
                  Ali, Ammar and
                  Hussain, Mustaali and
                  Nelson, Aimee},
  title        = {EEGPhasePy: A toolbox for real-time EEG phase
                   estimation
                  },
  month        = aug,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.21854656},
  url          = {https://doi.org/10.5281/zenodo.21854656},
}
```

## Licence

BSD 3-Clause Licence. See [LICENCE.md](LICENCE.md) for details.

## Acknowledgements

<img src="assets/ASC.png" height="80" style="margin-right: 20px;" /> <img src="assets/MacNeuro.png" height="80" />
