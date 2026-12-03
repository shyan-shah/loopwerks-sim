"""Shared test setup: shift reports written by any test go to a temporary folder, never to demo/."""
import pytest


@pytest.fixture(autouse=True)
def _reports_go_to_tmp(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("REPORT_DIR", str(tmp_path_factory.getbasetemp() / "reports"))
    monkeypatch.delenv("LEAK_MODEL", raising=False)
    monkeypatch.delenv("SIM_PHYSICS_CYCLES", raising=False)
