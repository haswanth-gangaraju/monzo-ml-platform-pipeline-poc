"""Tests for ML Model Registry."""

import pytest
from src.model_registry import ModelRegistry


@pytest.fixture
def registry():
    return ModelRegistry()


def test_register_model_version(registry):
    entry = registry.register(
        "fraud-detector", "1.0.0",
        artifact_path="s3://models/fraud-detector/1.0.0",
        metrics={"accuracy": 0.95},
    )
    assert entry["name"] == "fraud-detector"
    assert entry["version"] == "1.0.0"
    assert entry["stage"] == "development"


def test_register_duplicate_version_raises(registry):
    registry.register("m", "1.0.0", artifact_path="/models/m/1.0.0")
    with pytest.raises(ValueError, match="already exists"):
        registry.register("m", "1.0.0", artifact_path="/models/m/1.0.0-dup")


def test_list_versions(registry):
    registry.register("m", "1.0.0", artifact_path="/m/1")
    registry.register("m", "2.0.0", artifact_path="/m/2")
    versions = registry.list_versions("m")
    assert len(versions) == 2
    assert {v["version"] for v in versions} == {"1.0.0", "2.0.0"}


def test_promote_version(registry):
    registry.register("m", "1.0.0", artifact_path="/m/1")
    result = registry.promote("m", "1.0.0", "production")
    assert result["old_stage"] == "development"
    assert result["new_stage"] == "production"


def test_promote_invalid_stage_raises(registry):
    registry.register("m", "1.0.0", artifact_path="/m/1")
    with pytest.raises(ValueError, match="Invalid stage"):
        registry.promote("m", "1.0.0", "beta")


def test_rollback(registry):
    registry.register("m", "1.0.0", artifact_path="/m/1")
    registry.register("m", "2.0.0", artifact_path="/m/2")
    registry.promote("m", "1.0.0", "production")
    registry.promote("m", "2.0.0", "staging")
    result = registry.rollback("m")
    assert result["rolled_back_to"] == "2.0.0"
    assert "1.0.0" in result["demoted"]


def test_rollback_no_staging_raises(registry):
    registry.register("m", "1.0.0", artifact_path="/m/1")
    registry.promote("m", "1.0.0", "production")
    with pytest.raises(ValueError, match="No staging version"):
        registry.rollback("m")


def test_get_metadata(registry):
    registry.register(
        "m", "1.0.0",
        artifact_path="/m/1",
        metrics={"f1": 0.88},
        tags={"team": "ml"},
    )
    meta = registry.get_metadata("m", "1.0.0")
    assert meta["metrics"]["f1"] == 0.88
    assert meta["tags"]["team"] == "ml"


def test_list_models(registry):
    registry.register("a", "1.0.0", artifact_path="/a/1")
    registry.register("b", "1.0.0", artifact_path="/b/1")
    registry.register("b", "2.0.0", artifact_path="/b/2")
    models = registry.list_models()
    assert len(models) == 2
    model_b = next(m for m in models if m["name"] == "b")
    assert model_b["version_count"] == 2
