import os
import statistics
import sys
import time

import pytest

from EEGPhasePy.utils import timing
from EEGPhasePy.utils.timing import precise_sleep


def _overshoots(requested_duration, attempts):
    overshoots = []
    for _ in range(attempts):
        start_time = time.perf_counter()
        precise_sleep(requested_duration)
        overshoots.append(time.perf_counter() - start_time - requested_duration)
    return overshoots


DURATIONS = [(0.005, 50), (0.05, 50), (0.1, 10)]

# GitHub's macOS runners are small shared VMs that pause a busy-waiting
# process for tens of milliseconds now and then, which no code in
# precise_sleep can prevent. The precision checks are skipped there only;
# they still run on real Macs and on the Linux and Windows runners.
ON_MACOS_CI = sys.platform == "darwin" and bool(os.environ.get("CI"))


@pytest.mark.parametrize("requested_duration, attempts", DURATIONS)
def test_precise_sleep_never_returns_early(requested_duration, attempts):
    overshoots = _overshoots(requested_duration, attempts)

    assert min(overshoots) >= 0


# A non-RTOS cannot promise every wake-up, so this checks that precise_sleep
# is accurate in the typical case and within 3 ms for the large majority of
# attempts.
@pytest.mark.skipif(
    ON_MACOS_CI,
    reason="GitHub's macOS runners preempt busy-waiting processes",
)
@pytest.mark.parametrize("requested_duration, attempts", DURATIONS)
def test_precise_sleep_is_precise(requested_duration, attempts):
    overshoots = _overshoots(requested_duration, attempts)

    assert statistics.median(overshoots) < 0.001
    within_tolerance = sum(overshoot < 0.003 for overshoot in overshoots)
    assert within_tolerance >= 0.9 * attempts


def test_precise_sleep_returns_immediately_for_zero_duration():
    start_time = time.perf_counter()
    precise_sleep(0)
    elapsed_time = time.perf_counter() - start_time

    assert elapsed_time < 0.001


def test_precise_sleep_rejects_negative_duration():
    with pytest.raises(ValueError, match="duration must be non-negative"):
        precise_sleep(-0.001)


def test_high_priority_is_a_no_op_without_libsystem(monkeypatch):
    monkeypatch.setattr(timing, "_get_libsystem", lambda: None)

    with timing._high_priority():
        pass
