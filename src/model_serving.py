"""
ML Model Serving Simulator.

Simulates a production model serving layer with registration, deployment,
prediction routing, health checking, and A/B test traffic splitting.
"""

import uuid
import random
from datetime import datetime, timezone


class ModelServingPlatform:
    """Simulates an ML model serving platform."""

    def __init__(self):
        self._models = {}         # model_name -> model metadata
        self._deployments = {}    # model_name -> deployment info
        self._ab_tests = {}       # test_name -> A/B config

    def register_model(
        self,
        name: str,
        version: str,
        framework: str = "pytorch",
        metadata: dict | None = None,
    ) -> dict:
        """Register a model for serving.

        Args:
            name: Unique model name.
            version: Model version string.
            framework: ML framework (pytorch, tensorflow, sklearn, etc.).
            metadata: Optional additional metadata.

        Returns:
            Model registration dict.

        Raises:
            ValueError: If the model name is already registered.
        """
        if name in self._models:
            raise ValueError(f"Model '{name}' already registered")

        model = {
            "id": str(uuid.uuid4())[:8],
            "name": name,
            "version": version,
            "framework": framework,
            "metadata": metadata or {},
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self._models[name] = model
        return model

    def deploy(self, name: str, replicas: int = 2, gpu: bool = False) -> dict:
        """Deploy a registered model.

        Args:
            name: Model name to deploy.
            replicas: Number of serving replicas.
            gpu: Whether to use GPU instances.

        Returns:
            Deployment info dict.

        Raises:
            KeyError: If the model is not registered.
            ValueError: If the model is already deployed.
        """
        if name not in self._models:
            raise KeyError(f"Model '{name}' not registered")
        if name in self._deployments:
            raise ValueError(f"Model '{name}' is already deployed")

        deployment = {
            "model": name,
            "version": self._models[name]["version"],
            "replicas": replicas,
            "gpu": gpu,
            "status": "SERVING",
            "endpoint": f"/v1/models/{name}/predict",
            "deployed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._deployments[name] = deployment
        return deployment

    def predict(self, name: str, input_data: dict) -> dict:
        """Run a prediction against a deployed model.

        Args:
            name: Deployed model name.
            input_data: Input features dict.

        Returns:
            Prediction result dict.

        Raises:
            KeyError: If the model is not deployed.
        """
        if name not in self._deployments:
            raise KeyError(f"Model '{name}' is not deployed")

        # Simulate prediction
        prediction = {
            "model": name,
            "version": self._deployments[name]["version"],
            "prediction": round(random.random(), 4),
            "confidence": round(random.uniform(0.7, 0.99), 4),
            "input_features": len(input_data),
            "latency_ms": round(random.uniform(5, 50), 2),
        }
        return prediction

    def health_check(self, name: str) -> dict:
        """Check health of a deployed model.

        Raises:
            KeyError: If the model is not deployed.
        """
        if name not in self._deployments:
            raise KeyError(f"Model '{name}' is not deployed")

        deployment = self._deployments[name]
        return {
            "model": name,
            "status": deployment["status"],
            "replicas": deployment["replicas"],
            "healthy": deployment["status"] == "SERVING",
            "endpoint": deployment["endpoint"],
        }

    def create_ab_test(
        self,
        test_name: str,
        model_a: str,
        model_b: str,
        traffic_split: float = 0.5,
    ) -> dict:
        """Create an A/B test between two deployed models.

        Args:
            test_name: Unique test name.
            model_a: First model name (must be deployed).
            model_b: Second model name (must be deployed).
            traffic_split: Fraction of traffic to send to model_a (0-1).

        Returns:
            A/B test configuration dict.

        Raises:
            KeyError: If either model is not deployed.
            ValueError: If test_name already exists or split is invalid.
        """
        if test_name in self._ab_tests:
            raise ValueError(f"A/B test '{test_name}' already exists")
        if model_a not in self._deployments:
            raise KeyError(f"Model '{model_a}' is not deployed")
        if model_b not in self._deployments:
            raise KeyError(f"Model '{model_b}' is not deployed")
        if not 0 <= traffic_split <= 1:
            raise ValueError("traffic_split must be between 0 and 1")

        ab_test = {
            "name": test_name,
            "model_a": model_a,
            "model_b": model_b,
            "traffic_split_a": traffic_split,
            "traffic_split_b": round(1 - traffic_split, 4),
            "status": "ACTIVE",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._ab_tests[test_name] = ab_test
        return ab_test

    def route_request(self, test_name: str, input_data: dict) -> dict:
        """Route a request through an A/B test.

        Randomly selects model_a or model_b based on traffic split and
        returns the prediction along with routing info.

        Raises:
            KeyError: If the A/B test does not exist.
        """
        if test_name not in self._ab_tests:
            raise KeyError(f"A/B test '{test_name}' not found")

        ab = self._ab_tests[test_name]
        chosen = ab["model_a"] if random.random() < ab["traffic_split_a"] else ab["model_b"]
        prediction = self.predict(chosen, input_data)
        prediction["ab_test"] = test_name
        prediction["routed_to"] = chosen
        return prediction

    def undeploy(self, name: str) -> dict:
        """Remove a model deployment.

        Raises:
            KeyError: If the model is not deployed.
        """
        if name not in self._deployments:
            raise KeyError(f"Model '{name}' is not deployed")
        dep = self._deployments.pop(name)
        return {"undeployed": name, "was_version": dep["version"]}
