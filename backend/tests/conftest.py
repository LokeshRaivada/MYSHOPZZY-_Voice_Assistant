"""Global pytest fixtures ensuring tests never touch live Qdrant Cloud, spend unintended API credits, or hang."""

import ctypes
import os
from pathlib import Path
import sys
import threading

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core import config as config_module  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_external_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate every test to a per-test local Qdrant directory and unconfigured vendor keys (unless LIVE_LLM_TESTS=1)."""
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(config_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(config_module.settings, "QDRANT_API_KEY", "")
    monkeypatch.setattr(config_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))
    if os.getenv("LIVE_LLM_TESTS") != "1":
        monkeypatch.setattr(config_module.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config_module.settings, "SARVAM_API_KEY", "")
    yield
    qdrant_module.reset_qdrant_client_cache()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Enforce a 60-second per-test execution timeout so hung tests abort instead of blocking forever."""
    try:
        timeout_sec = max(1, int(os.getenv("PYTEST_TEST_TIMEOUT", "60")))
    except ValueError:
        timeout_sec = 60

    tid = threading.get_ident()

    def _abort_on_timeout() -> None:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(tid),
            ctypes.py_object(TimeoutError),
        )

    timer = threading.Timer(timeout_sec, _abort_on_timeout)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
