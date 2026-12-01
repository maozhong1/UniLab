from __future__ import annotations

import os
import threading

import pytest

from unilab.utils.cpu_affinity import pin_current_thread

pytestmark = pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="needs Linux CPU affinity"
)


def test_pin_current_thread_none_is_noop():
    before = os.sched_getaffinity(0)
    pin_current_thread(None)
    assert os.sched_getaffinity(0) == before


def test_pin_current_thread_rejects_empty():
    with pytest.raises(ValueError):
        pin_current_thread([])


def test_pin_current_thread_only_affects_calling_thread():
    allowed = sorted(os.sched_getaffinity(0))
    result: dict[str, set[int]] = {}

    def worker() -> None:
        pin_current_thread((allowed[0],))
        result["worker"] = os.sched_getaffinity(0)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert result["worker"] == {allowed[0]}
    assert os.sched_getaffinity(0) == set(allowed)  # the main thread is untouched
