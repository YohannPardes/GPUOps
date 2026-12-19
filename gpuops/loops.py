"""The process's loops: each runs on its own thread until a stop event is set, while the main thread serves."""

import logging
import threading
from collections.abc import Callable

log = logging.getLogger("gpuops")

Loop = Callable[[threading.Event], None]  # runs until the event is set


def run_every(tick: Callable[[], None], interval_s: float, stop: threading.Event) -> None:
    """Call tick, then wait interval_s, until stop is set. A tick that raises is logged and the next one still
    runs: one bad cycle must not stop monitoring for good."""
    while not stop.is_set():
        try:
            tick()
        except Exception:
            log.exception("tick failed")
        stop.wait(interval_s)


def run(serve: Callable[[], None], loops: list[Loop]) -> None:
    """Start each loop on its own thread, serve until serve returns (uvicorn returns on Ctrl+C or SIGTERM), then
    stop the loops and wait for each to finish its current pass."""
    stop = threading.Event()
    threads = [threading.Thread(target=loop, args=(stop,), daemon=True) for loop in loops]
    for thread in threads:
        thread.start()
    try:
        serve()
    finally:
        stop.set()
        for thread in threads:
            thread.join()
