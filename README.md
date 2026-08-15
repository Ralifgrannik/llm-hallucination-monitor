# LLM Hallucination Monitor

[![CI](https://github.com/Ralifgrannik/llm-hallucination-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/Ralifgrannik/llm-hallucination-monitor/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Production%20API-009688)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Production-oriented inference service for detecting hallucinated LLM responses from
`Qwen2.5-0.5B` hidden states.

The project turns the research pipeline from
[SMILES-HALLUCINATION-DETECTION](https://github.com/Ralifgrannik/SMILES-HALLUCINATION-DETECTION)
into an observable, containerized ML service with an HTTP API, PostgreSQL audit metadata,
Prometheus metrics, Grafana dashboards and continuous integration.

> This is an experimental classifier with a cross-validated AUROC of 73.68%, not a factuality
> guarantee. Its output should be used as an additional risk signal rather than a final decision.

## Architecture

```mermaid
flowchart LR
    A["Client"] --> B["FastAPI"]
    B --> C["Qwen2.5-0.5B"]
    C --> D["Hidden states"]
    D --> E["Mean / max pooling<br/>and layer residual"]
    E --> F["StandardScaler"]
    F --> G["Sparse L1 probe"]
    G --> H["Prediction"]
    H --> I["Hashed metadata<br/>PostgreSQL"]
    B --> J["Prometheus"]
    J --> K["Grafana"]
```

## Features

- `POST /predict` and `POST /batch-predict` inference endpoints;
- lazy model loading and explicit readiness checks;
- Qwen hidden-state feature extraction compatible with the research project;
- versioned `joblib` artifact containing the scaler, probe and decision threshold;
- privacy-preserving metadata storage: raw prompts and responses are never persisted;
- Prometheus request, latency, readiness and prediction metrics;
- pre-provisioned Grafana dashboard;
- Docker Compose environment with API, PostgreSQL, Prometheus and Grafana;
- unit and integration tests with dependency injection;
- Ruff, pytest and Docker build checks in GitHub Actions;
- reproducible training and latency benchmark commands.

## API Contract

### Prediction

```http
POST /predict
Content-Type: application/json
```

```json
{
  "prompt": "What is the capital of Australia?",
  "response": "The capital of Australia is Sydney."
}
```

Illustrative response:

```json
{
  "label": "hallucinated",
  "probability": 0.81,
  "model_version": "probe-20260815-120000",
  "latency_ms": 342.5
}
```

### Operations

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process liveness |
| `GET /ready` | Model and artifact readiness |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Interactive OpenAPI documentation |
| `POST /predict` | Single prediction |
| `POST /batch-predict` | Ordered batch of up to 32 predictions |

## Model Pipeline

For every prompt-response pair, the service:

1. concatenates the prompt and response;
2. tokenizes the text with a maximum length of 512 tokens;
3. extracts Qwen hidden states from layers 14, 16, 18 and 22;
4. applies mean and max pooling to the final 25 non-padding tokens;
5. adds the final-token representation difference between the last two layers;
6. produces an 8,064-dimensional feature vector;
7. standardizes the vector and applies the sparse logistic regression probe;
8. compares the hallucination probability with the validation-selected threshold.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Ralifgrannik/llm-hallucination-monitor.git
cd llm-hallucination-monitor
```

### 2. Add the training dataset

Place `dataset.csv` in `data/`. Required columns:

```text
prompt,response,label
```

The original dataset is available from
[SMILES-2026 Hallucination Detection](https://github.com/ahdr3w/SMILES-2026-Hallucination-Detection).

### 3. Train and export the probe

With a local Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,dev]"
python -m training.train_probe --data data/dataset.csv
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

The training command creates `artifacts/probe.joblib`. Extracted features are cached in
`artifacts/features.npz`, so repeated probe experiments do not require another Qwen forward pass.

Alternatively, train inside Docker:

```bash
docker compose --profile training run --rm train
```

### 4. Start the stack

```bash
docker compose up --build
```

Services:

| Service | URL | Credentials |
|---|---|---|
| API documentation | http://localhost:8000/docs | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | `admin` / `admin` |
| PostgreSQL | `localhost:5432` | See `docker-compose.yml` |

The first real prediction loads Qwen and may take longer while model files are downloaded.

### 5. Send a request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of Australia?",
    "response": "The capital of Australia is Sydney."
  }'
```

## Running Without Docker

```bash
pip install -e ".[ml,dev]"
uvicorn app.main:app --reload
```

Copy `.env.example` to `.env` to override the default configuration.

## Tests and Quality Checks

The lightweight API test suite does not download Qwen:

```bash
pip install -e ".[dev]"
pytest --cov=app --cov-report=term-missing
ruff check .
ruff format --check .
```

The suite covers:

- health and readiness semantics;
- request validation;
- single and batch inference contracts;
- model-unavailable behavior;
- Prometheus metrics exposure;
- privacy-preserving database storage;
- hidden-state aggregation shape when PyTorch is installed.

## Monitoring

The API exposes the following custom metrics:

```text
hallucination_api_requests_total
hallucination_inference_latency_seconds
hallucination_predictions_total
hallucination_model_ready
```

Grafana is provisioned with panels for:

- request rate;
- p95 inference latency;
- prediction distribution;
- model readiness.

## Privacy

The database stores only:

- SHA-256 hashes of the prompt and response;
- text lengths;
- prediction and probability;
- model version;
- latency and timestamp.

Raw prompts and responses are never written to PostgreSQL.

## Artifact Format

`probe.joblib` contains:

```text
scaler        fitted StandardScaler
classifier    fitted L1 LogisticRegression
threshold     validation-selected decision threshold
metadata      model version, layers, feature dimension and validation metrics
```

Generated artifacts are intentionally excluded from Git. For a public deployment, publish the
artifact in a versioned GitHub Release and include its SHA-256 checksum.

## Repository Structure

```text
.
├── app/
│   ├── api/                 # Routes and Pydantic contracts
│   ├── core/                # Configuration and JSON logging
│   ├── ml/                  # Extractor, artifact and inference runtime
│   ├── monitoring/          # Prometheus metrics
│   ├── database.py          # Privacy-preserving PostgreSQL storage
│   └── main.py              # FastAPI application factory
├── training/
│   ├── train_probe.py       # Feature extraction and probe export
│   └── benchmark.py         # Local latency benchmark
├── tests/                   # Unit and API integration tests
├── monitoring/              # Prometheus and Grafana configuration
├── artifacts/               # Generated model artifacts
├── data/                    # Local training data
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

## Limitations

- The probe was designed for `Qwen/Qwen2.5-0.5B` and is not model-agnostic.
- The research result is based on a small dataset of 689 labeled responses.
- Hidden-state extraction requires direct access to model internals.
- Prediction latency is higher than for a text-only classifier.
- The system detects statistical signals correlated with hallucinations; it does not verify facts.
- GPU execution is recommended for production-like latency.

## Roadmap

- publish a signed and checksummed probe artifact;
- add group-aware model evaluation;
- add feature-distribution drift monitoring;
- add dynamic batching and a background inference queue;
- benchmark CPU and GPU latency;
- add probability calibration;
- deploy a public demo environment.

## Related Project

The modeling research, cross-validation results and feature-selection experiments are documented in
[SMILES-HALLUCINATION-DETECTION](https://github.com/Ralifgrannik/SMILES-HALLUCINATION-DETECTION).

## License

Distributed under the [MIT License](LICENSE).

## Author

Developed by [Ralifgrannik](https://github.com/Ralifgrannik).
