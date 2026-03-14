"""Tests for Feature Engineering Pipeline."""

import math

import pytest
from src.feature_pipeline import FeaturePipeline


@pytest.fixture
def pipeline():
    return FeaturePipeline()


def test_define_feature(pipeline):
    feat = pipeline.define_feature("age", "int", description="User age")
    assert feat["name"] == "age"
    assert feat["dtype"] == "int"


def test_define_duplicate_raises(pipeline):
    pipeline.define_feature("dup", "float")
    with pytest.raises(ValueError, match="already defined"):
        pipeline.define_feature("dup", "float")


def test_define_invalid_dtype(pipeline):
    with pytest.raises(ValueError, match="Invalid dtype"):
        pipeline.define_feature("bad", "complex128")


def test_compute_features_no_transform(pipeline):
    pipeline.define_feature("amount", "float")
    result = pipeline.compute_features({"amount": 42.5})
    assert result["amount"] == 42.5


def test_compute_features_log_transform(pipeline):
    pipeline.define_feature("revenue", "float", transform="log")
    result = pipeline.compute_features({"revenue": 100.0})
    assert abs(result["revenue"] - math.log(100.0)) < 1e-6


def test_compute_features_normalize_transform(pipeline):
    pipeline.define_feature("score", "float", transform="normalize")
    result = pipeline.compute_features({"score": 85.0})
    assert result["score"] == 0.85


def test_compute_features_uppercase_transform(pipeline):
    pipeline.define_feature("category", "string", transform="uppercase")
    result = pipeline.compute_features({"category": "electronics"})
    assert result["category"] == "ELECTRONICS"


def test_put_and_get_features(pipeline):
    pipeline.define_feature("balance", "float")
    pipeline.define_feature("active", "bool")
    pipeline.put_features("user-1", {"balance": 100.0, "active": True})
    retrieved = pipeline.get_features("user-1")
    assert retrieved["balance"] == 100.0
    assert retrieved["active"] is True


def test_put_undefined_feature_raises(pipeline):
    with pytest.raises(ValueError, match="Undefined features"):
        pipeline.put_features("user-1", {"ghost_feature": 42})


def test_get_features_not_found_raises(pipeline):
    with pytest.raises(KeyError, match="not found"):
        pipeline.get_features("nobody")


def test_get_features_filtered(pipeline):
    pipeline.define_feature("a", "float")
    pipeline.define_feature("b", "int")
    pipeline.put_features("e1", {"a": 1.0, "b": 2})
    result = pipeline.get_features("e1", feature_names=["a"])
    assert "a" in result
    assert "b" not in result


def test_list_features(pipeline):
    pipeline.define_feature("x", "float", transform="log")
    pipeline.define_feature("y", "int")
    listing = pipeline.list_features()
    assert len(listing) == 2
    names = {f["name"] for f in listing}
    assert names == {"x", "y"}


def test_delete_feature(pipeline):
    pipeline.define_feature("temp", "float")
    result = pipeline.delete_feature("temp")
    assert result["deleted"] == "temp"
    assert pipeline.list_features() == []
