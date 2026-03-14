"""
ML Model Registry.

Provides model versioning, promotion, rollback, and metadata tracking
for a production ML platform.
"""

import uuid
from datetime import datetime, timezone


class ModelRegistry:
    """Manages model versioning and lifecycle."""

    VALID_STAGES = {"development", "staging", "production", "archived"}

    def __init__(self):
        self._models = {}  # model_name -> list of version dicts

    def register(
        self,
        name: str,
        version: str,
        artifact_path: str,
        metrics: dict | None = None,
        tags: dict | None = None,
    ) -> dict:
        """Register a new model version.

        Args:
            name: Model name.
            version: Semantic version string.
            artifact_path: Path or URI to model artifacts.
            metrics: Optional evaluation metrics.
            tags: Optional key-value tags.

        Returns:
            Version registration dict.

        Raises:
            ValueError: If the same version already exists for this model.
        """
        if name not in self._models:
            self._models[name] = []

        existing_versions = {v["version"] for v in self._models[name]}
        if version in existing_versions:
            raise ValueError(
                f"Version '{version}' already exists for model '{name}'"
            )

        entry = {
            "id": str(uuid.uuid4())[:8],
            "name": name,
            "version": version,
            "artifact_path": artifact_path,
            "metrics": metrics or {},
            "tags": tags or {},
            "stage": "development",
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self._models[name].append(entry)
        return entry

    def list_versions(self, name: str) -> list:
        """List all versions of a model.

        Raises:
            KeyError: If the model does not exist.
        """
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found")
        return [
            {
                "version": v["version"],
                "stage": v["stage"],
                "registered_at": v["registered_at"],
            }
            for v in self._models[name]
        ]

    def promote(self, name: str, version: str, stage: str) -> dict:
        """Promote a model version to a new stage.

        Args:
            name: Model name.
            version: Version to promote.
            stage: Target stage (development, staging, production, archived).

        Returns:
            Updated version dict.

        Raises:
            KeyError: If the model or version is not found.
            ValueError: If the stage is invalid.
        """
        if stage not in self.VALID_STAGES:
            raise ValueError(
                f"Invalid stage '{stage}'. Valid: {self.VALID_STAGES}"
            )

        entry = self._find_version(name, version)
        old_stage = entry["stage"]
        entry["stage"] = stage
        return {
            "name": name,
            "version": version,
            "old_stage": old_stage,
            "new_stage": stage,
        }

    def rollback(self, name: str) -> dict:
        """Rollback the production model to the previous production version.

        Demotes the current production version to staging and promotes the
        most recent staging version to production.

        Returns:
            Rollback result dict.

        Raises:
            KeyError: If the model is not found.
            ValueError: If no staging version is available for rollback.
        """
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found")

        versions = self._models[name]
        production = [v for v in versions if v["stage"] == "production"]
        staging = [v for v in versions if v["stage"] == "staging"]

        if not staging:
            raise ValueError(
                f"No staging version available for rollback of model '{name}'"
            )

        # Demote current production to staging
        for v in production:
            v["stage"] = "staging"

        # Promote latest staging to production
        rollback_target = staging[-1]
        rollback_target["stage"] = "production"

        return {
            "name": name,
            "rolled_back_to": rollback_target["version"],
            "demoted": [v["version"] for v in production],
        }

    def get_metadata(self, name: str, version: str) -> dict:
        """Get full metadata for a specific model version.

        Raises:
            KeyError: If the model or version is not found.
        """
        entry = self._find_version(name, version)
        return dict(entry)

    def list_models(self) -> list:
        """List all registered model names with version counts."""
        return [
            {"name": name, "version_count": len(versions)}
            for name, versions in self._models.items()
        ]

    # ---- internal helpers ----

    def _find_version(self, name: str, version: str) -> dict:
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found")
        for v in self._models[name]:
            if v["version"] == version:
                return v
        raise KeyError(f"Version '{version}' not found for model '{name}'")
