from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ProbeArtifact:
    scaler: Any
    classifier: Any
    threshold: float
    metadata: dict[str, Any]


def load_probe_artifact(path: Path) -> ProbeArtifact:
    if not path.exists():
        raise FileNotFoundError(
            f"Probe artifact not found at {path}. Run `python -m training.train_probe` first."
        )

    try:
        import joblib
    except ImportError as exc:
        raise RuntimeError("joblib is required to load the probe artifact") from exc

    payload = joblib.load(path)
    required = {"scaler", "classifier", "threshold", "metadata"}
    missing = required.difference(payload)
    if missing:
        raise ValueError(f"Invalid artifact. Missing keys: {sorted(missing)}")

    threshold = float(payload["threshold"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The stored classification threshold must be between 0 and 1")

    return ProbeArtifact(
        scaler=payload["scaler"],
        classifier=payload["classifier"],
        threshold=threshold,
        metadata=dict(payload["metadata"]),
    )
