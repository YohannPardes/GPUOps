"""attempt: a failing step is logged and gives None, so the loop calling it goes on."""

import logging

import pytest

from gpuops.guard import attempt


def test_a_step_that_works_gives_its_result() -> None:
    assert attempt("placing jobs", lambda: 42) == 42


def test_a_step_that_fails_is_logged_and_gives_none(caplog: pytest.LogCaptureFixture) -> None:
    def broken() -> int:
        raise RuntimeError("the store is gone")

    with caplog.at_level(logging.ERROR):
        assert attempt("placing jobs", broken) is None

    [record] = caplog.records
    assert "placing jobs" in record.getMessage()
    assert record.exc_info is not None  # the traceback is kept


def test_an_interrupt_is_not_swallowed() -> None:
    def interrupted() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        attempt("placing jobs", interrupted)
