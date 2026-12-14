"""Global pytest fixtures ensuring tests never touch live Qdrant Cloud or spend API credits."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core import config as config_module  # noqa: E402
from app.services import qdrant_service as qdrant_module  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_external_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate every test to a per-test local Qdrant directory and unconfigured vendor keys."""
    qdrant_module.reset_qdrant_client_cache()
    monkeypatch.setattr(config_module.settings, "QDRANT_URL", "")
    monkeypatch.setattr(config_module.settings, "QDRANT_API_KEY", "")
    monkeypatch.setattr(config_module.settings, "QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(config_module.settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config_module.settings, "SARVAM_API_KEY", "")
    yield
    qdrant_module.reset_qdrant_client_cache()
