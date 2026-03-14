"""Tests for ML Model Serving Platform."""

import pytest
from src.model_serving import ModelServingPlatform


@pytest.fixture
def platform():
    return ModelServingPlatform()


def test_register_model(platform):
    model = platform.register_model("fraud-detector", "1.0.0", framework="pytorch")
    assert model["name"] == "fraud-detector"
    assert model["version"] == "1.0.0"
    assert model["framework"] == "pytorch"


def test_register_duplicate_raises(platform):
    platform.register_model("dup", "1.0.0")
    with pytest.raises(ValueError, match="already registered"):
        platform.register_model("dup", "2.0.0")


def test_deploy_model(platform):
    platform.register_model("recommender", "1.0.0")
    dep = platform.deploy("recommender", replicas=3, gpu=True)
    assert dep["model"] == "recommender"
    assert dep["replicas"] == 3
    assert dep["gpu"] is True
    assert dep["status"] == "SERVING"
    assert "/v1/models/recommender/predict" in dep["endpoint"]


def test_deploy_unregistered_raises(platform):
    with pytest.raises(KeyError, match="not registered"):
        platform.deploy("ghost")


def test_deploy_already_deployed_raises(platform):
    platform.register_model("m", "1.0")
    platform.deploy("m")
    with pytest.raises(ValueError, match="already deployed"):
        platform.deploy("m")


def test_predict(platform):
    platform.register_model("scorer", "1.0.0")
    platform.deploy("scorer")
    result = platform.predict("scorer", {"feature_a": 1.5, "feature_b": 2.0})
    assert result["model"] == "scorer"
    assert "prediction" in result
    assert "confidence" in result
    assert result["input_features"] == 2


def test_predict_undeployed_raises(platform):
    platform.register_model("cold", "1.0.0")
    with pytest.raises(KeyError, match="not deployed"):
        platform.predict("cold", {"x": 1})


def test_health_check(platform):
    platform.register_model("healthy", "1.0.0")
    platform.deploy("healthy")
    health = platform.health_check("healthy")
    assert health["healthy"] is True
    assert health["status"] == "SERVING"


def test_create_ab_test(platform):
    platform.register_model("model_a", "1.0")
    platform.register_model("model_b", "2.0")
    platform.deploy("model_a")
    platform.deploy("model_b")
    ab = platform.create_ab_test("exp1", "model_a", "model_b", traffic_split=0.7)
    assert ab["name"] == "exp1"
    assert ab["traffic_split_a"] == 0.7
    assert ab["traffic_split_b"] == 0.3


def test_route_request(platform):
    platform.register_model("a", "1.0")
    platform.register_model("b", "2.0")
    platform.deploy("a")
    platform.deploy("b")
    platform.create_ab_test("test1", "a", "b", traffic_split=0.5)
    result = platform.route_request("test1", {"x": 1})
    assert result["ab_test"] == "test1"
    assert result["routed_to"] in ("a", "b")


def test_undeploy(platform):
    platform.register_model("temp", "1.0")
    platform.deploy("temp")
    result = platform.undeploy("temp")
    assert result["undeployed"] == "temp"
    with pytest.raises(KeyError):
        platform.health_check("temp")
