import argparse
import json
import statistics
import time

from app.core.config import Settings
from app.ml.runtime import ModelRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure local inference latency")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    runtime = ModelRuntime(Settings())
    runtime.load()
    prompt = "What is the capital of Australia?"
    response = "The capital of Australia is Sydney."
    runtime.predict(prompt, response)

    timings = []
    for _ in range(args.runs):
        started = time.perf_counter()
        runtime.predict(prompt, response)
        timings.append((time.perf_counter() - started) * 1000)

    sorted_timings = sorted(timings)
    p95_index = max(0, min(len(sorted_timings) - 1, round(0.95 * len(sorted_timings)) - 1))
    result = {
        "runs": args.runs,
        "p50_ms": statistics.median(timings),
        "p95_ms": sorted_timings[p95_index],
        "mean_ms": statistics.mean(timings),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
