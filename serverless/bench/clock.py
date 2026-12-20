"""Keep the client awake, and refuse to record measurements if it was not.

A laptop that sleeps during a run invalidates it. On macOS the monotonic clock that
paces and times requests stops while the machine sleeps, so a paced schedule silently
compresses into a burst on wake. A request signed before the sleep is sent after it
and rejected (SigV4 signatures are only accepted for about five minutes). And the
functions' idle execution environments are reclaimed, so the next requests are cold
starts. All of that happened in an earlier run of this harness, so the harness now:

* holds a ``caffeinate -i -s`` assertion on macOS for as long as the run lasts (it is
  released when the process exits; no power setting is changed), and
* compares the wall clock with the monotonic clock. They advance together while the
  machine is awake; a gap of more than ``threshold_s`` means the machine slept or the
  clock was set, and the run is aborted instead of recording confounded samples.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import time
from typing import Callable, Iterator


class ClientSuspended(Exception):
    """The client machine slept (or its clock was set) during the run."""


class SuspendMonitor:
    def __init__(self, threshold_s: float = 1.0, *, wall: Callable[[], float] = time.time, mono: Callable[[], float] = time.perf_counter):
        self.threshold_s = threshold_s
        self._wall, self._mono = wall, mono
        self.baseline = wall() - mono()
        self.max_gap_s = 0.0

    def gap(self) -> float:
        """Seconds the wall clock has moved ahead of (or behind) the monotonic clock since start."""
        value = (self._wall() - self._mono()) - self.baseline
        self.max_gap_s = max(self.max_gap_s, abs(value))
        return value

    def check(self, where: str) -> None:
        value = self.gap()
        if abs(value) > self.threshold_s:
            raise ClientSuspended(
                f"client clock gap of {value:.1f} s at {where}: the machine slept or its clock was set; "
                "the measurements of this run are not valid"
            )


@contextlib.contextmanager
def keep_awake() -> Iterator[str | None]:
    """Prevent idle and system sleep on macOS while the block runs; elsewhere do nothing."""
    exe = shutil.which("caffeinate") if sys.platform == "darwin" else None
    if exe is None:
        yield None
        return
    proc = subprocess.Popen([exe, "-i", "-s", "-w", str(os.getpid())])  # noqa: S603 - fixed argv, resolved executable
    try:
        yield "caffeinate -i -s for the duration of the run"
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
