"""The entry point's loops: the tick keeps running through errors, and everything stops when serving ends."""

import threading

import pytest

from gpuops.loops import Loop, run, run_every

WAIT_S = 5  # a guard against hanging, never reached when the code works


def test_run_every_ticks_until_stopped() -> None:
    stop, ticks = threading.Event(), []

    def tick() -> None:
        ticks.append(1)
        if len(ticks) == 3:
            stop.set()

    run_every(tick, 0, stop)

    assert len(ticks) == 3


def test_a_tick_that_raises_does_not_stop_the_loop() -> None:
    stop, ticks = threading.Event(), []

    def tick() -> None:
        ticks.append(1)
        if len(ticks) == 3:
            stop.set()
        raise RuntimeError("a bad cycle")

    run_every(tick, 0, stop)

    assert len(ticks) == 3


def test_run_every_does_nothing_once_stopped() -> None:
    stop, ticks = threading.Event(), []
    stop.set()

    run_every(lambda: ticks.append(1), 0, stop)

    assert ticks == []


def test_loops_run_while_serving_and_stop_when_serving_ends() -> None:
    started = [threading.Event(), threading.Event()]
    stopped: list[int] = []

    def loop(n: int) -> Loop:
        def body(stop: threading.Event) -> None:
            started[n].set()
            stop.wait(WAIT_S)
            stopped.append(n)

        return body

    def serve() -> None:
        assert all(s.wait(WAIT_S) for s in started), "the loops did not start before serving"
        assert stopped == []

    run(serve, [loop(0), loop(1)])

    assert sorted(stopped) == [0, 1]  # run returns only once every loop has finished


def test_loops_stop_when_serving_fails() -> None:
    stopped: list[bool] = []

    def body(stop: threading.Event) -> None:
        stop.wait(WAIT_S)
        stopped.append(stop.is_set())

    def serve() -> None:
        raise OSError("port in use")

    with pytest.raises(OSError):
        run(serve, [body])

    assert stopped == [True]
