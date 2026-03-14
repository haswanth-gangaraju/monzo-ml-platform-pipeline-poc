# ML Platform Pipeline POC

Proof-of-concept demonstrating ML platform engineering skills for model serving, feature engineering, training orchestration, and model registry management.

## Modules

- **model_serving** - Simulates ML model deployment, prediction, health checks, and A/B test traffic routing
- **feature_pipeline** - Feature definition, computation with transforms, and feature store operations
- **training_orchestrator** - Training job submission, status tracking, metric comparison, and model promotion
- **model_registry** - Model versioning, stage promotion, rollback, and metadata management

## Setup

```bash
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest -q
```
