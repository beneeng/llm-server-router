"""The memory manager's decisions must reach the router log.

Nothing configured logging for the `mlx_server` loggers, so "Starting model" and
"Evicting" (info) were dropped and the log never showed why a model was or was not
stopped. Importing the router now enables them.
"""
from __future__ import annotations

import logging

import mlx_server.router  # noqa: F401  (importing configures the logging)


def test_memory_decisions_are_logged():
    assert logging.getLogger("mlx_server.memory").isEnabledFor(logging.INFO)


def test_configuring_twice_adds_no_second_handler():
    from mlx_server.router import _configure_logging

    log = logging.getLogger("mlx_server")
    before = len(log.handlers)
    _configure_logging()
    assert len(log.handlers) == before
