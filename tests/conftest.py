import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.ml.predictor import PredictionResult
from app.ml.runtime import ModelUnavailableError


class FakeRuntime:
    def __init__(self, ready: bool = True, fail: bool = False) -> None:
        self.is_ready = ready
        self.fail = fail

    def load(self) -> None:
        self.is_ready = True

    def status(self) -> dict[str, object]:
        return {
            "ready": self.is_ready,
            "artifact_exists": self.is_ready,
            "model_name": "fake-qwen",
            "last_error": None if self.is_ready else "artifact missing",
        }

    def predict(self, prompt: str, response: str) -> PredictionResult:
        if self.fail:
            raise ModelUnavailableError("probe artifact is unavailable")
        probability = 0.81 if "Sydney" in response else 0.12
        return PredictionResult(
            label="hallucinated" if probability >= 0.5 else "truthful",
            probability=probability,
            model_version="test-1.0",
            latency_ms=12.5,
        )

    def predict_batch(self, items: list[tuple[str, str]]) -> list[PredictionResult]:
        return [self.predict(prompt, response) for prompt, response in items]


class FakeDatabase:
    def __init__(self) -> None:
        self.records: list[tuple[str, str, PredictionResult]] = []

    def initialize(self) -> None:
        return None

    def log_prediction(self, prompt: str, response: str, result: PredictionResult) -> None:
        self.records.append((prompt, response, result))

    def close(self) -> None:
        return None


@pytest.fixture
def settings() -> Settings:
    return Settings(
        environment="test",
        database_enabled=False,
        model_load_on_startup=False,
    )


@pytest.fixture
def fake_runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def fake_database() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture
def client(
    settings: Settings,
    fake_runtime: FakeRuntime,
    fake_database: FakeDatabase,
) -> TestClient:
    app = create_app(settings=settings, runtime=fake_runtime, database=fake_database)
    with TestClient(app) as test_client:
        yield test_client
