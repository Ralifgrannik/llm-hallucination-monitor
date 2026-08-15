import logging
from pathlib import Path
from threading import RLock
from typing import Any

from app.core.config import Settings
from app.ml.artifacts import load_probe_artifact
from app.ml.extractor import QwenHiddenStateExtractor
from app.ml.predictor import HallucinationPredictor, PredictionResult
from app.monitoring.metrics import MODEL_READY

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    pass


class ModelRuntime:
    """Own the model lifecycle and serialize access to the inference model."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._predictor: HallucinationPredictor | None = None
        self._lock = RLock()
        self._last_error: str | None = None

    def load(self) -> None:
        with self._lock:
            if self._predictor is not None:
                return
            try:
                artifact = load_probe_artifact(Path(self.settings.model_artifact_path))
                extractor = QwenHiddenStateExtractor(
                    model_name=self.settings.model_name,
                    device=self.settings.model_device,
                    max_length=self.settings.max_length,
                    selected_layers=artifact.metadata.get("selected_layers", (14, 16, 18, 22)),
                )
                extractor.load()
                self._predictor = HallucinationPredictor(extractor, artifact)
                self._last_error = None
                MODEL_READY.set(1)
                logger.info("Model runtime loaded successfully")
            except Exception as exc:
                self._last_error = str(exc)
                MODEL_READY.set(0)
                logger.exception("Unable to load model runtime")
                raise ModelUnavailableError(str(exc)) from exc

    def predict(self, prompt: str, response: str) -> PredictionResult:
        with self._lock:
            if self._predictor is None:
                self.load()
            assert self._predictor is not None
            return self._predictor.predict(prompt, response)

    def predict_batch(self, items: list[tuple[str, str]]) -> list[PredictionResult]:
        return [self.predict(prompt, response) for prompt, response in items]

    def status(self) -> dict[str, Any]:
        artifact_exists = Path(self.settings.model_artifact_path).exists()
        return {
            "ready": self._predictor is not None,
            "artifact_exists": artifact_exists,
            "model_name": self.settings.model_name,
            "last_error": self._last_error,
        }
