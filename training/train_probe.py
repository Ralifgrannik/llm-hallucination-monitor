import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from app.ml.aggregation import DEFAULT_LAYERS
from app.ml.extractor import QwenHiddenStateExtractor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export the hallucination probe")
    parser.add_argument("--data", type=Path, default=Path("data/dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/probe.joblib"))
    parser.add_argument("--features-cache", type=Path, default=Path("artifacts/features.npz"))
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--max-samples", type=int)
    return parser.parse_args()


def load_dataset(path: Path, max_samples: int | None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"prompt", "response", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=list(required)).reset_index(drop=True)
    frame["label"] = frame["label"].astype(float).astype(int)
    if not set(frame["label"]).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 and 1")
    if max_samples:
        frame = frame.iloc[:max_samples].copy()
    return frame


def extract_features(
    frame: pd.DataFrame,
    extractor: QwenHiddenStateExtractor,
    cache_path: Path,
    force: bool,
) -> np.ndarray:
    if cache_path.exists() and not force:
        cached = np.load(cache_path)
        features = cached["features"]
        if len(features) == len(frame):
            return features

    features = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame), desc="Extracting features"):
        features.append(extractor.extract(str(row.prompt), str(row.response)))
    matrix = np.vstack(features)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=matrix)
    return matrix


def select_threshold(probabilities: np.ndarray, labels: np.ndarray) -> float:
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.1, 0.9, 161):
        score = f1_score(labels, probabilities >= threshold, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold


def main() -> None:
    args = parse_args()
    frame = load_dataset(args.data, args.max_samples)
    extractor = QwenHiddenStateExtractor(
        model_name=args.model_name,
        device=args.device,
        max_length=args.max_length,
        selected_layers=DEFAULT_LAYERS,
    )
    features = extract_features(frame, extractor, args.features_cache, args.force_extract)
    labels = frame["label"].to_numpy()

    x_train, x_val, y_train, y_val = train_test_split(
        features,
        labels,
        test_size=args.validation_size,
        random_state=42,
        stratify=labels,
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    classifier = LogisticRegression(
        penalty="l1",
        C=0.05,
        max_iter=3000,
        class_weight="balanced",
        random_state=42,
        solver="liblinear",
    )
    classifier.fit(x_train_scaled, y_train)
    probabilities = classifier.predict_proba(x_val_scaled)[:, 1]
    threshold = select_threshold(probabilities, y_val)
    predictions = probabilities >= threshold
    metrics = {
        "accuracy": accuracy_score(y_val, predictions),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "auroc": roc_auc_score(y_val, probabilities),
    }
    metadata = {
        "version": datetime.now(UTC).strftime("probe-%Y%m%d-%H%M%S"),
        "base_model": args.model_name,
        "selected_layers": list(DEFAULT_LAYERS),
        "feature_dim": int(features.shape[1]),
        "max_length": args.max_length,
        "dataset_size": len(frame),
        "validation_size": len(y_val),
        "validation_metrics": metrics,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "classifier": classifier,
            "threshold": threshold,
            "metadata": metadata,
        },
        args.output,
    )
    print(json.dumps({"artifact": str(args.output), "threshold": threshold, **metadata}, indent=2))


if __name__ == "__main__":
    main()
