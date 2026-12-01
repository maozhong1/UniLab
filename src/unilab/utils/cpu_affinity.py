"""CPU affinity helpers for the calling thread (Linux)."""

from __future__ import annotations

import os
from collections.abc import Iterable


def pin_current_thread(cpu_ids: Iterable[int] | None) -> None:
    """Restrict the *calling thread* (not the whole process) to ``cpu_ids``.

    ``None`` is a no-op. Linux only: ``os.sched_setaffinity(0, ...)`` with pid 0 applies to the
    calling thread, and threads created afterwards inherit it. Cold path: call once at thread
    start, never from a hot loop.
    """
    if cpu_ids is None:
        return
    ids = {int(cpu_id) for cpu_id in cpu_ids}
    if not ids:
        raise ValueError("cpu_ids must not be empty")
    os.sched_setaffinity(0, ids)
