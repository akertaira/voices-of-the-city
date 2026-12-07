"""Behavioural checks with the real encoder. Skipped unless RUN_SLOW=1 (downloads ~470 MB)."""

import os

import pytest

from voices.api.service import RouterService, resolve_model_dir
from voices.config import MODELS

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to use the real encoder"),
]


@pytest.fixture(scope="module")
def service():
    return RouterService(resolve_model_dir(MODELS))


@pytest.mark.parametrize(
    "text, department",
    [
        ("The national football team won the championship final on penalties.", "Sports & Youth"),
        ("Сборная по футболу выиграла финал чемпионата по пенальти.", "Sports & Youth"),
        ("Doctors warn that the flu vaccine is needed before winter.", "Public Health"),
    ],
)
def test_clear_messages_reach_the_right_queue(service, text, department):
    assert service.predict(text)["department"] == department


def test_language_is_detected_for_kazakh(service):
    assert service.predict("Футболдан ұлттық құрама чемпионаттың финалында жеңіске жетті.")["detected_language"] == "kk"
