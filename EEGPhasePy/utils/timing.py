import contextlib
import ctypes
import ctypes.util
import sys
import time
from typing import Iterator, Optional

# qos_class_t values from <sys/qos.h>
_QOS_CLASS_USER_INTERACTIVE = 0x21
_QOS_CLASS_DEFAULT = 0x15

# Whether to sleep before the final busy-wait. On macOS time.sleep() can wake
# tens of milliseconds late, even for 1 ms sleeps (seen on GitHub's macOS
# runners), which no busy-wait margin can absorb, so there the whole wait
# is a busy-wait.
_SLEEP_BEFORE_BUSY_WAIT = sys.platform != 'darwin'

# Time left for the final busy-wait. It must exceed the worst oversleep of
# time.sleep(). Before Python 3.11, time.sleep() on Windows wakes on the
# system timer tick (about 15.6 ms), so it can overshoot by a whole tick;
# 3.11+ uses a high-resolution timer.
if sys.platform == 'win32' and sys.version_info < (3, 11):
    _BUSY_WAIT_DURATION = 0.02
else:
    _BUSY_WAIT_DURATION = 0.01

_libsystem: Optional[ctypes.CDLL] = None
_libsystem_loaded = False


def _get_libsystem() -> Optional[ctypes.CDLL]:
    """Load libSystem once on macOS; return None elsewhere or on failure."""
    global _libsystem, _libsystem_loaded
    if _libsystem_loaded:
        return _libsystem
    _libsystem_loaded = True
    if sys.platform != 'darwin':
        return None
    try:
        path = ctypes.util.find_library('System') or 'libSystem.dylib'
        lib = ctypes.CDLL(path)
        lib.pthread_self.restype = ctypes.c_void_p
        lib.pthread_self.argtypes = []
        lib.pthread_get_qos_class_np.restype = ctypes.c_int
        lib.pthread_get_qos_class_np.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.pthread_set_qos_class_self_np.restype = ctypes.c_int
        lib.pthread_set_qos_class_self_np.argtypes = [
            ctypes.c_uint, ctypes.c_int]
    except (OSError, AttributeError):
        return None
    _libsystem = lib
    return lib


@contextlib.contextmanager
def _high_priority() -> Iterator[None]:
    """
    Raise the calling thread to the user-interactive QoS class on macOS.

    At the default QoS, macOS adds timer leeway (coalescing) to sleeps and
    lowers the priority of threads that spin, so both the sleep and the
    busy-wait phase of :func:`precise_sleep` can wake late. The previous QoS
    class is restored on exit. This is best effort and a no-op on other
    platforms or if the call fails.
    """
    lib = _get_libsystem()
    if lib is None:
        yield
        return

    qos = ctypes.c_uint(0)
    relpri = ctypes.c_int(0)
    restore = lib.pthread_get_qos_class_np(
        lib.pthread_self(), ctypes.byref(qos), ctypes.byref(relpri)) == 0
    raised = lib.pthread_set_qos_class_self_np(
        _QOS_CLASS_USER_INTERACTIVE, 0) == 0
    try:
        yield
    finally:
        if raised:
            # QOS_CLASS_UNSPECIFIED (0) cannot be set explicitly, so a thread
            # that had no class goes back to the default one
            previous = qos.value if restore and qos.value else \
                _QOS_CLASS_DEFAULT
            lib.pthread_set_qos_class_self_np(previous, relpri.value)


def precise_sleep(duration: float) -> None:
    """
    Sleep for a low-jitter duration in seconds.

    This helper reduces wake-up variability compared to a single
    ``time.sleep()`` call on general-purpose operating systems. It uses a
    deadline-based hybrid strategy: sleep in larger chunks while there is
    still time remaining, then do a short busy-wait for the final few
    milliseconds to more closely match the target deadline. On macOS, where
    a sleep can wake tens of milliseconds late, the whole wait is a
    busy-wait, which keeps one CPU core busy for its duration; the thread
    is raised to the user-interactive QoS class for the wait so the
    busy-wait is not deprioritised. On Windows with Python 3.10, whose
    sleeps are rounded to the ~15.6 ms system timer tick, the busy-wait
    covers the last 20 ms instead of 10 ms.

    Parameters
    ----------
    duration : float
        Time to wait in seconds. Must be non-negative.

    Notes
    -----
    This is not a real-time operating system guarantee. It reduces jitter for
    trigger timing on non-RTOS systems, but OS scheduling and hardware latency
    can still affect the final delivery time. It never returns early.

    macOS is not recommended when exact delays matter: even with the
    busy-wait, macOS can pause the process during a wait and make it tens of
    milliseconds late. Measure the wait on the computer you will use.
    """
    if duration < 0:
        raise ValueError("duration must be non-negative")

    if duration == 0:
        return

    end_time = time.perf_counter() + duration
    busy_wait_duration = _BUSY_WAIT_DURATION

    with _high_priority():
        if _SLEEP_BEFORE_BUSY_WAIT and duration > 0.05:
            while True:
                remaining = end_time - time.perf_counter()
                if remaining <= busy_wait_duration:
                    break
                time.sleep(remaining - busy_wait_duration)

        while time.perf_counter() < end_time:
            pass
