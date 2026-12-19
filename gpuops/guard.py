"""Keeps one failing step of a background loop from stopping the steps after it."""

import logging
from collections.abc import Callable

log = logging.getLogger(__name__)


def attempt[T](what: str, step: Callable[[], T]) -> T | None:
    """The step's result, or None if it raised: the error is logged as the failure of `what`, and the caller
    goes on with its next step."""
    try:
        return step()
    except Exception:  # whatever went wrong, the next step still runs; an interrupt still stops the loop
        log.exception("%s failed", what)
        return None
