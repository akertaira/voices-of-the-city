"""Quality gate for packaged models: CI fails if a registered version is not fit to serve.

The thresholds encode the release rule from the README: the production version must not be less
accurate or less fair than the version it replaced, and no language may fall below a floor.
"""

import json

import pytest

from voices.config import LANG_ORDER, MODELS

REGISTRY = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))


def metrics(version: str) -> dict:
    return json.loads((MODELS / f"router-{version}" / "metadata.json").read_text(encoding="utf-8"))["metrics"]


@pytest.mark.parametrize("version", list(REGISTRY["versions"]))
def test_every_version_meets_the_floor(version):
    m = metrics(version)
    assert m["test_accuracy"] >= 0.70
    assert all(m["test_accuracy_by_language"][lang] >= 0.40 for lang in LANG_ORDER)
    assert m["auto_routed_accuracy"] >= 0.85  # the human-review threshold does its job on unseen data


def test_production_is_not_worse_than_previous():
    prod, prev = metrics(REGISTRY["production"]), metrics(REGISTRY["previous"])
    assert prod["test_accuracy"] >= prev["test_accuracy"] - 0.01
    assert prod["test_accuracy_gap"] <= prev["test_accuracy_gap"] + 0.01
