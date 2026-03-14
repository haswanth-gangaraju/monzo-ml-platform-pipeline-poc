"""
Feature Engineering Pipeline.

Provides feature definition, computation from raw data, and a
simulated feature store for get/put operations.
"""

from datetime import datetime, timezone


class FeaturePipeline:
    """Manages feature definitions, computation, and storage."""

    VALID_DTYPES = {"float", "int", "string", "bool", "categorical"}

    def __init__(self):
        self._feature_defs = {}   # feature_name -> definition
        self._feature_store = {}  # entity_id -> {feature_name: value}

    def define_feature(
        self,
        name: str,
        dtype: str,
        description: str = "",
        transform: str | None = None,
    ) -> dict:
        """Define a new feature.

        Args:
            name: Unique feature name.
            dtype: Data type (float, int, string, bool, categorical).
            description: Human-readable description.
            transform: Optional transformation expression (e.g. "log").

        Returns:
            Feature definition dict.

        Raises:
            ValueError: If the feature already exists or dtype is invalid.
        """
        if name in self._feature_defs:
            raise ValueError(f"Feature '{name}' already defined")
        if dtype not in self.VALID_DTYPES:
            raise ValueError(
                f"Invalid dtype '{dtype}'. Valid: {self.VALID_DTYPES}"
            )

        definition = {
            "name": name,
            "dtype": dtype,
            "description": description,
            "transform": transform,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._feature_defs[name] = definition
        return definition

    def compute_features(self, raw_data: dict, feature_names: list | None = None) -> dict:
        """Compute feature values from raw data.

        Applies basic transformations defined in feature definitions.
        Only computes features that have matching keys in raw_data.

        Args:
            raw_data: Dict of raw field names to values.
            feature_names: Optional list to limit which features to compute.

        Returns:
            Dict of feature_name -> computed value.
        """
        targets = feature_names or list(self._feature_defs.keys())
        result = {}

        for fname in targets:
            if fname not in self._feature_defs:
                continue
            if fname not in raw_data:
                continue

            fdef = self._feature_defs[fname]
            raw_value = raw_data[fname]

            # Apply simple transformations
            if fdef["transform"] == "log" and isinstance(raw_value, (int, float)):
                import math
                result[fname] = math.log(raw_value) if raw_value > 0 else 0.0
            elif fdef["transform"] == "normalize" and isinstance(raw_value, (int, float)):
                result[fname] = raw_value / 100.0
            elif fdef["transform"] == "uppercase" and isinstance(raw_value, str):
                result[fname] = raw_value.upper()
            else:
                result[fname] = raw_value

        return result

    def put_features(self, entity_id: str, features: dict) -> dict:
        """Store features for an entity in the feature store.

        Args:
            entity_id: Entity identifier (e.g. user_id, transaction_id).
            features: Dict of feature_name -> value.

        Returns:
            Confirmation dict.

        Raises:
            ValueError: If any feature name is not defined.
        """
        undefined = [f for f in features if f not in self._feature_defs]
        if undefined:
            raise ValueError(
                f"Undefined features: {undefined}. Define them first."
            )

        if entity_id not in self._feature_store:
            self._feature_store[entity_id] = {}

        self._feature_store[entity_id].update(features)
        self._feature_store[entity_id]["_updated_at"] = (
            datetime.now(timezone.utc).isoformat()
        )

        return {
            "entity_id": entity_id,
            "features_stored": list(features.keys()),
            "total_features": len(self._feature_store[entity_id]) - 1,
        }

    def get_features(self, entity_id: str, feature_names: list | None = None) -> dict:
        """Retrieve features for an entity from the feature store.

        Args:
            entity_id: Entity identifier.
            feature_names: Optional list to limit which features to return.

        Returns:
            Dict of feature_name -> value.

        Raises:
            KeyError: If the entity is not in the store.
        """
        if entity_id not in self._feature_store:
            raise KeyError(f"Entity '{entity_id}' not found in feature store")

        stored = self._feature_store[entity_id]
        if feature_names:
            return {k: stored[k] for k in feature_names if k in stored}
        return {k: v for k, v in stored.items() if k != "_updated_at"}

    def list_features(self) -> list:
        """Return all feature definitions."""
        return [
            {"name": f["name"], "dtype": f["dtype"], "transform": f["transform"]}
            for f in self._feature_defs.values()
        ]

    def delete_feature(self, name: str) -> dict:
        """Delete a feature definition.

        Raises:
            KeyError: If the feature is not defined.
        """
        if name not in self._feature_defs:
            raise KeyError(f"Feature '{name}' not defined")
        self._feature_defs.pop(name)
        return {"deleted": name}
