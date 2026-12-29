"""Send concurrent /predict requests, to watch the autoscaler react.

Usage:
    python load_test.py [base_url] [--seconds 120] [--workers 8]
"""

import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import requests

from test_service import HIGH_RISK


def worker(url, deadline):
    results = []
    while time.monotonic() < deadline:
        start = time.monotonic()
        try:
            # A new connection each time, so the Service spreads load over new pods
            status = requests.post(url, json=HIGH_RISK, timeout=10).status_code
        except requests.RequestException as error:
            status = type(error).__name__
        results.append((status, time.monotonic() - start))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url", nargs="?", default="http://localhost:30080")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    deadline = time.monotonic() + args.seconds
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(worker, f"{args.base_url}/predict", deadline)
            for _ in range(args.workers)
        ]
        results = [result for future in futures for result in future.result()]

    latencies = sorted(latency for _, latency in results)
    print(f"Requests: {len(results)} ({len(results) / args.seconds:.1f}/s)")
    print(f"Results:  {dict(Counter(status for status, _ in results))}")
    print(f"Latency:  median {latencies[len(latencies) // 2] * 1000:.0f} ms, "
          f"p95 {latencies[int(len(latencies) * 0.95)] * 1000:.0f} ms")


if __name__ == "__main__":
    main()
