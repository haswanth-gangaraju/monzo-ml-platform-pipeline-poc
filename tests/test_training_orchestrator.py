"""Tests for Training Job Orchestrator."""

import pytest
from src.training_orchestrator import TrainingOrchestrator


@pytest.fixture
def orchestrator():
    return TrainingOrchestrator()


def test_submit_job(orchestrator):
    job = orchestrator.submit_job(
        "fraud-model",
        hyperparameters={"lr": 0.001, "epochs": 10},
        dataset="transactions-v2",
    )
    assert job["model_name"] == "fraud-model"
    assert job["status"] == "PENDING"
    assert job["hyperparameters"]["lr"] == 0.001
    assert job["dataset"] == "transactions-v2"


def test_update_status(orchestrator):
    job = orchestrator.submit_job("m", {"lr": 0.01})
    job_id = job["job_id"]
    updated = orchestrator.update_status(
        job_id, "COMPLETED", metrics={"accuracy": 0.95}
    )
    assert updated["status"] == "COMPLETED"
    assert updated["metrics"]["accuracy"] == 0.95
    assert updated["completed_at"] is not None


def test_update_status_invalid_raises(orchestrator):
    job = orchestrator.submit_job("m", {"lr": 0.01})
    with pytest.raises(ValueError, match="Invalid status"):
        orchestrator.update_status(job["job_id"], "EXPLODED")


def test_update_status_not_found_raises(orchestrator):
    with pytest.raises(KeyError, match="not found"):
        orchestrator.update_status("job-ghost", "RUNNING")


def test_get_status(orchestrator):
    job = orchestrator.submit_job("m", {"lr": 0.01})
    status = orchestrator.get_status(job["job_id"])
    assert status["status"] == "PENDING"
    assert status["model_name"] == "m"


def test_compare_metrics(orchestrator):
    j1 = orchestrator.submit_job("m", {"lr": 0.01})
    j2 = orchestrator.submit_job("m", {"lr": 0.001})
    orchestrator.update_status(
        j1["job_id"], "COMPLETED", metrics={"accuracy": 0.90, "loss": 0.3}
    )
    orchestrator.update_status(
        j2["job_id"], "COMPLETED", metrics={"accuracy": 0.95, "loss": 0.2}
    )
    comparison = orchestrator.compare_metrics(j1["job_id"], j2["job_id"])
    assert comparison["comparison"]["accuracy"]["winner"] == j2["job_id"]
    assert comparison["comparison"]["loss"]["winner"] == j1["job_id"]


def test_compare_metrics_incomplete_raises(orchestrator):
    j1 = orchestrator.submit_job("m", {"lr": 0.01})
    j2 = orchestrator.submit_job("m", {"lr": 0.001})
    orchestrator.update_status(j1["job_id"], "COMPLETED", metrics={"accuracy": 0.9})
    with pytest.raises(ValueError, match="not COMPLETED"):
        orchestrator.compare_metrics(j1["job_id"], j2["job_id"])


def test_promote_model(orchestrator):
    job = orchestrator.submit_job("classifier", {"lr": 0.01})
    orchestrator.update_status(
        job["job_id"], "COMPLETED", metrics={"accuracy": 0.92}
    )
    result = orchestrator.promote_model(job["job_id"])
    assert result["model_name"] == "classifier"
    assert result["promoted_job"] == job["job_id"]
    assert result["previous_job"] is None


def test_promote_non_completed_raises(orchestrator):
    job = orchestrator.submit_job("m", {"lr": 0.01})
    with pytest.raises(ValueError, match="Cannot promote"):
        orchestrator.promote_model(job["job_id"])


def test_list_jobs(orchestrator):
    orchestrator.submit_job("a", {"lr": 0.01})
    orchestrator.submit_job("b", {"lr": 0.02})
    orchestrator.submit_job("a", {"lr": 0.03})
    all_jobs = orchestrator.list_jobs()
    assert len(all_jobs) == 3
    a_jobs = orchestrator.list_jobs(model_name="a")
    assert len(a_jobs) == 2
