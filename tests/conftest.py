"""Every test reads a frozen copy of models.json (tests/fixtures/models.json), so registering, renaming or removing a
model in the real registry does not change what the tests expect (model ids, defaults, the launcher's menu order)."""
from pathlib import Path

import pytest

from corridorkey_respill import registry as R

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "models.json"


@pytest.fixture(autouse=True)
def _frozen_registry(monkeypatch):
    monkeypatch.setattr(R, "REGISTRY", FIXTURE)


@pytest.fixture(autouse=True)
def _weights_present(monkeypatch, request):
    """The launcher stops when a model's weights are missing; the tests run without the weight files."""
    if "real_weights_check" not in request.keywords:
        from corridorkey_respill import launcher
        monkeypatch.setattr(launcher, "missing_weights", lambda entries: [])


def pytest_configure(config):
    config.addinivalue_line("markers", "real_weights_check: run the launcher's real weights check")
