import os

import pytest

# Unit tests run without downloading the 470 MB encoder: a deterministic hashing encoder
# with the same output dimension stands in for it. tests/test_real_model.py covers the real one.
os.environ.setdefault("VOICES_ENCODER", "hashing")


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from voices.api.main import app

    with TestClient(app) as test_client:
        yield test_client
