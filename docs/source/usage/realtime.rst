Real-time phase estimation
==========================

Performing phase estimation in real time introduces a set of practical engineering challenges that are largely absent from offline analysis.
Even if phase is estimated perfectly, if the surrounding system is not accounted for a large degree of error in estimation will be introduced.
The two most important sources of error are **delay** and **jitter**.

Delay and jitter
-----------------

**Delay** is the time between an event occurring and your system being able to act on it.
There are two critical delay legs:

- **Amplifier → software**: There is always some lag between the moment a sample is acquired and the moment the software receives and processes it.
  This includes transmission time over USB or network, operating system scheduling latency, and any buffering inside the driver or SDK.

- **Software → stimulator**: Once the software decides to deliver a stimulus, a command must be sent to the stimulation device
  (e.g. a TMS coil, a tES device, or an audio/visual output). The stimulator then takes some additional time to actually deliver
  the stimulus. Together these add up to the total output delay.

The combined effect is that by the time a stimulus is actually delivered, the brain has moved on from the phase that was estimated.
If this total delay is not accounted for, stimuli will land at systematically wrong phases.

**Jitter** is trial-to-trial variability in any of these delays. A constant delay is straightforward to compensate for:
you simply estimate the phase at a fixed time in the future rather than at the present moment. Jitter is harder because it
means the compensation must account for a range of possible delays rather than a single value. Sources of jitter include:

- Operating system scheduling: most general-purpose operating systems do not guarantee when a process will be given CPU time,
  so the time between packet arrival and algorithm execution varies.
- USB and network transmission: packet delivery times are not perfectly regular.
- Stimulator hardware: some devices have variable internal processing times between receiving a trigger command and delivering the stimulus.

In practice, both delay and jitter exist simultaneously in every part of the pipeline. Some amplifiers and stimulators are
better characterised than others, and it is worth measuring these quantities empirically for your specific hardware combination
before designing a phase estimation experiment.

Practically, to account for delay, you should measure the average and standard deviation of time from requesting a packet to receiving that packet on many trials, and perform a similar analysis for sending the stimulus.
You should account for this delay in your phase estimation algorithm by either detecting an earlier phase or subtracting this amount from the time you wait to schedule a trigger for ETP-like algorithms.

You want to minimize things that cause jitter: close background applications, use EEGPhasePy's :py:func:`~EEGPhasePy.utils.timing.precise_sleep`
(see :doc:`precise_sleep`) rather than ``time.sleep``, which can introduce ~10 ms of jitter, and use lower latency methods for communicating with the
stimulation hardware (e.g. for TMS, use a parallel port rather than a serial port). Run the experiment on Linux or Windows if
you can: on macOS a wait can occasionally end tens of milliseconds late, even with ``precise_sleep``
(see :ref:`precise-sleep-platforms`).

Measuring estimator latency
----------------------------

The estimator itself adds to the software delay: every call to ``predict`` takes time, and the brain keeps moving while it runs. At 10 Hz, every
millisecond spent in ``predict`` is 3.6° of phase. The call also has to finish before the next packet arrives, otherwise packets queue up and the
delay grows. With a 500 Hz packet rate, for example, each call has a budget of 2 ms.

Both the typical and the worst-case cost matter. The median tells you the delay to compensate for, and a high percentile (e.g. the 99th) tells you
how much jitter the estimator adds. As a rough guide, on one Windows machine running Python 3.14 with a 500-sample window, we measured:

.. list-table::
   :header-rows: 1

   * - Estimator
     - Median per ``predict`` call
     - 99th percentile
   * - ETP
     - 0.21 ms
     - 0.57 ms
   * - PHASTIMATE
     - 0.78 ms
     - 4.3 ms
   * - EPN
     - 0.06 ms
     - 0.30 ms

These numbers depend heavily on your CPU, operating system, Python version, sampling rate, window length, filter order and (for PHASTIMATE) AR order,
so measure them on the computer you will run the experiment on, with the same settings. The script below fits each estimator on simulated data and
times 1000 ``predict`` calls on consecutive windows:

.. code-block:: python
   :caption: Measure predict latency on your hardware

   import time

   import numpy as np
   import scipy.signal as signal

   from EEGPhasePy.estimators import ETP, PHASTIMATE, EPN


   def measure_latency(predict, recording, window_len, n_calls=1000):
       '''Time n_calls predict calls on consecutive windows of recording.'''
       latencies = []
       for i in range(n_calls):
           window = recording[i:i + window_len]
           start = time.perf_counter()
           predict(window)
           latencies.append(time.perf_counter() - start)

       latencies_ms = 1000 * np.array(latencies)
       return np.median(latencies_ms), np.percentile(latencies_ms, 99)


   fs = 1000
   window_len = int(0.5 * fs)  # 500 ms window = 500 samples at 1000 Hz
   t = np.arange(0, 200, 1 / fs)
   recording = np.sin(2 * np.pi * 10 * t) + np.random.normal(0, 2, len(t))

   rt_filter = signal.firwin(120, [8, 12], fs=fs, pass_zero=False)
   gt_filter = signal.firwin(300, [8, 12], fs=fs, pass_zero=False)

   etp = ETP(rt_filter, gt_filter, fs).fit(recording, min_ipi=int(fs / 12))
   phastimate = PHASTIMATE(rt_filter, gt_filter, fs)
   epn = EPN(rt_filter, gt_filter, fs).fit(recording)

   estimators = {
       'ETP': lambda w: etp.predict(w, 0),
       'PHASTIMATE': lambda w: phastimate.predict(w, 0, 10),
       'EPN': lambda w: epn.predict(w, 0, 10),
   }

   for name, predict in estimators.items():
       predict(recording[:window_len])  # warm-up call, not timed
       median, p99 = measure_latency(predict, recording, window_len)
       print(f"{name}: median {median:.2f} ms, 99th percentile {p99:.2f} ms")

Replace the simulated recording, filters and estimator settings with the ones from your experiment to get representative numbers. Run it with the
same background load you expect during the experiment, since other processes competing for the CPU mostly show up in the 99th percentile.

Once you know the latency, add the median to the rest of your measured software delay and compensate for it in the same way: for current-phase
estimators such as PHASTIMATE and EPN, target an earlier phase. For ETP, pass the total delay in samples as ``min_samples_to_wait``, then wait the
returned number of samples minus that delay before sending the trigger. ``min_samples_to_wait`` guarantees this difference is never negative.

Packet send rates
------------------

A challenge that receives less attention than delay and jitter, but that has equally important consequences for algorithm selection,
is the **packet send rate** of the amplifier.

EEG amplifiers do not send one sample at a time. They accumulate samples into packets and transmit them at a fixed rate.
The packet send rate determines how many times per second your software receives new data and can therefore run the phase
estimation algorithm. Common configurations range from a few packets per second up to several hundred.

For algorithms that **estimate the current phase**, such as PHASTIMATE, the algorithm fires when the estimated phase is
sufficiently close to the target phase. The number of opportunities to hit the target each second is bounded by the packet
send rate. Because EEG phase changes continuously and rapidly (a 10 Hz oscillation completes a full 360° cycle in 100 ms),
a low send rate means the algorithm checks phase only a handful of times per cycle. The probability of the estimated phase
being within a narrow tolerance of the target on any given check is low, so many cycles will pass without a trigger being
generated. In the extreme case, with very low send rates, this type of algorithm becomes practically unusable — you may
wait many seconds between successful detections.

For algorithms that **predict the timing of a future phase** — such as ETP — this constraint is much less severe. Rather
than waiting until the phase is "already there," the algorithm schedules a trigger to fire at the predicted future time.
As long as at least one prediction is made somewhere in the relevant window, a trigger can be scheduled accurately. The
packet send rate still affects the resolution of that prediction, but the algorithm is not fundamentally dependent on
happening to check at exactly the right moment.

This makes timing-prediction algorithms the more practical choice when working with amplifiers that have low or variable
packet send rates, or when communicating with an amplifier over a protocol that does not support high-frequency polling.

Choosing an estimator
----------------------

The table below summarizes the practical trade-offs between the estimators in EEGPhasePy. Latencies are the example measurements from
`Measuring estimator latency`_; measure your own before relying on them.

.. list-table::
   :header-rows: 1
   :widths: 14 22 22 22 20

   * - Estimator
     - Packet send rate
     - ``predict`` latency (median / 99th percentile)
     - Training data needed
     - Compute cost
   * - :doc:`ETP <etp>`
     - Works with low or variable rates, since it schedules a future trigger
     - 0.21 / 0.57 ms
     - About 3 minutes of resting-state EEG with the default ``fit`` settings
     - Low. Fitting takes seconds; each ``predict`` call is one filter and a peak search
   * - :doc:`PHASTIMATE <ar>`
     - Needs a high rate, since it only triggers when the current phase is on target (the original work used 500 Hz)
     - 0.78 / 4.3 ms
     - None with sensible defaults. :doc:`Parameter optimization <optimization>` needs resting-state EEG
     - Highest per call, since an AR model is fit to every window and the tail latency is long. Optimization can take over 10 minutes
   * - :doc:`EPN <epn>`
     - Needs a high rate, for the same reason as PHASTIMATE
     - 0.06 / 0.30 ms
     - A few minutes of resting-state EEG (:cite:t:`Liu2025-epn` used 4 minutes)
     - Lowest per call (one small forward pass). Training takes a few seconds to a minute

As a rule of thumb, if your amplifier only delivers a few packets per second, use ETP. If you have a high packet rate and can collect a few minutes
of resting-state EEG before the experiment, EPN is the cheapest per call. If you cannot collect training data, PHASTIMATE works out of the box,
provided its per-call latency fits within your packet interval.
