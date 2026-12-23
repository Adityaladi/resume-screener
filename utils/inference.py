"""Process-local CPU admission control shared by Flask and Streamlit."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from threading import BoundedSemaphore, Event
from time import monotonic
from typing import TypeVar

T = TypeVar("T")
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
_capacity = BoundedSemaphore(2)  # One active, one pending.


class Busy(RuntimeError):
    """The process has no free inference slots."""


def run(func: Callable[..., T], *args, timeout: float = 30) -> T:
    if not _capacity.acquire(blocking=False):
        raise Busy("Inference busy. Retry later.")
    deadline = monotonic() + timeout
    abandoned = Event()

    def execute() -> T:
        if abandoned.is_set() or monotonic() >= deadline:
            raise TimeoutError("Request expired before execution.")
        return func(*args)

    try:
        future = _worker.submit(execute)
    except RuntimeError:
        _capacity.release()
        raise
    future.add_done_callback(lambda _: _capacity.release())
    try:
        return future.result(timeout=max(0, deadline - monotonic()))
    except FutureTimeout as exc:
        # Future.cancel releases callbacks before the executor drains its work
        # item. Keep the reservation until even an abandoned item is dequeued.
        abandoned.set()
        raise TimeoutError("Inference timed out.") from exc
