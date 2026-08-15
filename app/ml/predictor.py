from dataclasses import dataclass
from time import perf_counter

import numpy as np

from app.ml.artifacts import ProbeArtifact
from app.ml.extractor import QwenHiddenStateExtractor


@dataclass(frozen=True)
class PredictionResult:
    label: str
    probability: float
    model_version: str
    latency_ms: float


class HallucinationPredictor:
    def __init__(self, extractor: QwenHiddenStateExtractor, artifact: ProbeArtifact) -> None:
        self.extractor = extractor
        self.artifact = artifact

    def predict(self, prompt: str, response: str) -> PredictionResult:
        started = perf_counter()
        features = self.extractor.extract(prompt, response).reshape(1, -1)
        scaled = self.artifact.scaler.transform(features)
        probability = float(self.artifact.classifier.predict_proba(scaled)[0, 1])
        label = "hallucinated" if probability >= self.artifact.threshold else "truthful"
        latency_ms = (perf_counter() - started) * 1000
        return PredictionResult(
            label=label,
            probability=float(np.clip(probability, 0.0, 1.0)),
            model_version=str(self.artifact.metadata.get("version", "unknown")),
            latency_ms=latency_ms,
        )
