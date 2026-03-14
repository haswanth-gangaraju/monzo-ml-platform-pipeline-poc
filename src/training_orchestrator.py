"""
Training Job Orchestrator.

Manages ML training job submission, status tracking, metric comparison,
and model promotion workflows.
"""

import uuid
from datetime import datetime, timezone


class TrainingOrchestrator:
    """Orchestrates ML training jobs and model promotion."""

    VALID_STATUSES = {"PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"}

    def __init__(self):
        self._jobs = {}        # job_id -> job info
        self._promoted = {}    # model_name -> promoted job_id

    def submit_job(
        self,
        model_name: str,
        hyperparameters: dict,
        dataset: str = "default",
        compute: str = "gpu-t4",
    ) -> dict:
        """Submit a new training job.

        Args:
            model_name: Name of the model being trained.
            hyperparameters: Training hyperparameters.
            dataset: Dataset identifier.
            compute: Compute resource type.

        Returns:
            Job submission dict with job_id.
        """
        job_id = f"job-{str(uuid.uuid4())[:8]}"
        job = {
            "job_id": job_id,
            "model_name": model_name,
            "hyperparameters": hyperparameters,
            "dataset": dataset,
            "compute": compute,
            "status": "PENDING",
            "metrics": {},
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
        }
        self._jobs[job_id] = job
        return job

    def update_status(self, job_id: str, status: str, metrics: dict | None = None) -> dict:
        """Update a job's status and optionally its metrics.

        Args:
            job_id: Job identifier.
            status: New status (must be a valid status).
            metrics: Optional metrics dict (e.g. accuracy, loss).

        Returns:
            Updated job dict.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the status is invalid.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")
        if status not in self.VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Valid: {self.VALID_STATUSES}"
            )

        job = self._jobs[job_id]
        job["status"] = status
        if metrics:
            job["metrics"].update(metrics)
        if status in ("COMPLETED", "FAILED", "CANCELLED"):
            job["completed_at"] = datetime.now(timezone.utc).isoformat()
        return job

    def get_status(self, job_id: str) -> dict:
        """Get the current status of a training job.

        Raises:
            KeyError: If the job does not exist.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")
        job = self._jobs[job_id]
        return {
            "job_id": job_id,
            "model_name": job["model_name"],
            "status": job["status"],
            "metrics": job["metrics"],
        }

    def compare_metrics(self, job_id_a: str, job_id_b: str) -> dict:
        """Compare metrics between two completed jobs.

        Args:
            job_id_a: First job.
            job_id_b: Second job.

        Returns:
            Comparison dict with per-metric differences.

        Raises:
            KeyError: If either job does not exist.
            ValueError: If either job is not COMPLETED.
        """
        for jid in (job_id_a, job_id_b):
            if jid not in self._jobs:
                raise KeyError(f"Job '{jid}' not found")
            if self._jobs[jid]["status"] != "COMPLETED":
                raise ValueError(f"Job '{jid}' is not COMPLETED")

        metrics_a = self._jobs[job_id_a]["metrics"]
        metrics_b = self._jobs[job_id_b]["metrics"]
        all_keys = set(metrics_a.keys()) | set(metrics_b.keys())

        comparison = {}
        for key in all_keys:
            val_a = metrics_a.get(key)
            val_b = metrics_b.get(key)
            if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)):
                comparison[key] = {
                    "job_a": val_a,
                    "job_b": val_b,
                    "diff": round(val_a - val_b, 6),
                    "winner": job_id_a if val_a > val_b else job_id_b,
                }
            else:
                comparison[key] = {"job_a": val_a, "job_b": val_b}

        return {
            "job_a": job_id_a,
            "job_b": job_id_b,
            "comparison": comparison,
        }

    def promote_model(self, job_id: str) -> dict:
        """Promote a completed training job's model to production.

        Args:
            job_id: The job whose model to promote.

        Returns:
            Promotion confirmation dict.

        Raises:
            KeyError: If the job does not exist.
            ValueError: If the job is not COMPLETED.
        """
        if job_id not in self._jobs:
            raise KeyError(f"Job '{job_id}' not found")
        job = self._jobs[job_id]
        if job["status"] != "COMPLETED":
            raise ValueError(
                f"Cannot promote job '{job_id}' -- status is '{job['status']}'"
            )

        model_name = job["model_name"]
        previous = self._promoted.get(model_name)
        self._promoted[model_name] = job_id

        return {
            "model_name": model_name,
            "promoted_job": job_id,
            "previous_job": previous,
            "metrics": job["metrics"],
        }

    def list_jobs(self, model_name: str | None = None) -> list:
        """List all training jobs, optionally filtered by model name."""
        jobs = list(self._jobs.values())
        if model_name:
            jobs = [j for j in jobs if j["model_name"] == model_name]
        return [
            {
                "job_id": j["job_id"],
                "model_name": j["model_name"],
                "status": j["status"],
                "submitted_at": j["submitted_at"],
            }
            for j in jobs
        ]
