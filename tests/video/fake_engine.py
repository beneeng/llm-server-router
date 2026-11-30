"""A job backend that needs no weights, for testing the video machinery."""
from __future__ import annotations

from mlx_server.backend_base import JobBackend


class FakeVideoBackend(JobBackend):
    name = "fake-video"
    env = "fake-video"
    packages = ("fake-engine==1.0",)
    families = frozenset({"basic", "other"})
