from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

from .conftest import FakeDatabase, FakeRuntime


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "version": "0.1.0",
        "environment": "test",
    }


def test_ready(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["ready"] is True


def test_not_ready_returns_503(settings: Settings) -> None:
    app = create_app(
        settings=settings,
        runtime=FakeRuntime(ready=False),
        database=FakeDatabase(),
    )
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["artifact_exists"] is False


def test_predict(client: TestClient, fake_database: FakeDatabase) -> None:
    response = client.post(
        "/predict",
        json={
            "prompt": "What is the capital of Australia?",
            "response": "The capital of Australia is Sydney.",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["label"] == "hallucinated"
    assert payload["probability"] == 0.81
    assert payload["model_version"] == "test-1.0"
    assert len(fake_database.records) == 1


def test_batch_predict_preserves_order(client: TestClient) -> None:
    response = client.post(
        "/batch-predict",
        json={
            "items": [
                {"prompt": "Question one", "response": "Sydney"},
                {"prompt": "Question two", "response": "Canberra"},
            ]
        },
    )
    assert response.status_code == 200
    assert [item["label"] for item in response.json()["results"]] == [
        "hallucinated",
        "truthful",
    ]


def test_invalid_empty_prompt_returns_422(client: TestClient) -> None:
    response = client.post("/predict", json={"prompt": "", "response": "answer"})
    assert response.status_code == 422


def test_unavailable_artifact_returns_503(settings: Settings) -> None:
    app = create_app(
        settings=settings,
        runtime=FakeRuntime(fail=True),
        database=FakeDatabase(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"prompt": "Question", "response": "Answer"},
        )
    assert response.status_code == 503
    assert "artifact" in response.json()["detail"]


def test_metrics_endpoint(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "hallucination_api_requests_total" in response.text
