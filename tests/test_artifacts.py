from pathlib import Path

import pytest

from app.ml.artifacts import load_probe_artifact


def test_missing_artifact_has_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_probe"):
        load_probe_artifact(tmp_path / "missing.joblib")
