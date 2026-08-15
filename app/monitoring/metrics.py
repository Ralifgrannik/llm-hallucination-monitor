from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "hallucination_api_requests_total",
    "Total API requests",
    ("endpoint", "status"),
)
INFERENCE_LATENCY = Histogram(
    "hallucination_inference_latency_seconds",
    "End-to-end model inference latency",
    ("endpoint",),
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
PREDICTIONS = Counter(
    "hallucination_predictions_total",
    "Predictions grouped by output label",
    ("label",),
)
MODEL_READY = Gauge(
    "hallucination_model_ready",
    "Whether the model and probe artifact are loaded",
)
