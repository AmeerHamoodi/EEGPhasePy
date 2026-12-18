Precise sleeping
================

When scheduling a real-time stimulus, the delay between deciding to trigger
and sending the trigger should be as consistent as possible. The
:py:func:`~EEGPhasePy.utils.timing.precise_sleep` helper waits for a requested
number of seconds using a combination of regular sleeping and a short final
busy-wait.

.. warning::

   macOS is not recommended for experiments that need exact stimulus delays.
   Waits on macOS are usually accurate, but the operating system can pause the
   process partway through a wait and make it tens of milliseconds late. See
   :ref:`precise-sleep-platforms`.

Using ``precise_sleep``
-----------------------

Import the function from the timing utility module. Durations are specified in
seconds, so ``0.05`` requests a 50 millisecond wait:

.. code-block:: python
   :caption: Wait for 50 milliseconds

   from EEGPhasePy.utils.timing import precise_sleep

   precise_sleep(0.05)

The function accepts non-negative durations. A duration of ``0`` returns
immediately, while a negative duration raises ``ValueError``.

Measuring the wait
------------------

You can measure the actual delay with Python's monotonic, high-resolution
``time.perf_counter`` clock:

.. code-block:: python
   :caption: Measure a precise sleep

   import time

   from EEGPhasePy.utils.timing import precise_sleep

   requested_duration = 0.05
   start_time = time.perf_counter()
   precise_sleep(requested_duration)
   elapsed_time = time.perf_counter() - start_time

   print(f"Requested: {requested_duration * 1000:.1f} ms")
   print(f"Elapsed: {elapsed_time * 1000:.1f} ms")

Testing timing reliability
--------------------------

Timing can vary because of operating system scheduling and other processes
running on the computer. To evaluate reliability, repeat the measurement over
multiple trials and inspect the difference between the requested and measured
durations:

.. code-block:: python
   :caption: Measure timing over 20 trials

   import time

   from EEGPhasePy.utils.timing import precise_sleep

   requested_duration = 0.05
   tolerance = 0.001
   results = []

   for _ in range(20):
       start_time = time.perf_counter()
       precise_sleep(requested_duration)
       elapsed_time = time.perf_counter() - start_time
       results.append(elapsed_time)

   successful_trials = sum(
       abs(elapsed_time - requested_duration) <= tolerance
       for elapsed_time in results
   )

   print(f"Trials within 1 ms: {successful_trials}/{len(results)}")

.. _precise-sleep-platforms:

Platform differences
--------------------

For waits longer than 50 ms, ``precise_sleep`` sleeps until shortly before
the deadline and busy-waits (repeatedly checks the clock) for the rest; waits
of 50 ms or less are a busy-wait throughout. A busy-wait ends on time but
keeps one CPU core fully occupied, so it is kept short where the platform
allows. How it behaves depends on the operating system:

Linux
   Sleeps, then busy-waits for the last 10 ms.

Windows
   Sleeps, then busy-waits for the last 10 ms. On Python 3.10, where
   ``time.sleep`` can only wake on the ~15.6 ms system timer tick, the
   busy-wait covers the last 20 ms. Python 3.11 and later use a
   high-resolution timer.

macOS
   ``time.sleep`` can wake tens of milliseconds late, even for sleeps of
   1 ms, so ``precise_sleep`` busy-waits for the whole duration of every wait and asks macOS
   to run the thread at its highest priority while it waits. This uses one CPU
   core for as long as the wait lasts. It makes the typical wait accurate, but
   macOS can still pause the process during a wait, making that wait tens of
   milliseconds late. This happens regularly on GitHub's shared macOS
   runners, which is why the test suite skips its precision checks there.
   On a real Mac it depends on the hardware and on what else is running.

On every platform ``precise_sleep`` never returns early. If an experiment
needs exact delays, run it on Linux or Windows. If you have to use macOS,
measure the wait many times on that computer, with the experiment's other
software running, before relying on it (see `Testing timing reliability`_
and :doc:`realtime`).

``precise_sleep`` reduces timing jitter on general-purpose operating systems,
but it does not provide a hard real-time guarantee. For experiments that
require precise stimulus delivery, measure the complete hardware pipeline,
including amplifier, operating system, and stimulator delays.
