from __future__ import annotations

import pytest

from fake_engine import FakeVideoBackend
from mlx_server.backends import BACKENDS


@pytest.fixture
def fake_backend(monkeypatch) -> FakeVideoBackend:
    backend = FakeVideoBackend()
    monkeypatch.setitem(BACKENDS, backend.name, backend)
    return backend
