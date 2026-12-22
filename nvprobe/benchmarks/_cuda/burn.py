#!/usr/bin/env python3
"""Sustained GPU compute burn — detects thermal/power throttling over time.

Runs a dense matmul (cuBLAS SGEMM) in a tight loop for the configured duration
while a background thread samples GPU clocks, temperature, power draw, and
utilization via nvidia-smi. Produces time-series metrics for throttling and
utilization analysis.

Usage:
    python -m nvprobe.benchmarks._cuda.burn --gpu 0 --duration 30 --size 8192
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from typing import Any

from nvprobe.benchmarks.burn import _sample_clocks, _summarize_samples

try:
    import cupy as cp
    import numpy as np
except ImportError as exc:
    print(json.dumps({"error": f"CuPy import failed: {exc}"}))
    sys.exit(1)


def run_burn(gpu_index: int, size: int, duration_sec: int) -> dict[str, Any]:
    """Run sustained matmul burn and return time-series metrics."""
    with cp.cuda.Device(gpu_index):
        # Allocate matrices (numpy→cupy avoids CTK requirement)
        a = cp.array(np.random.randn(size, size).astype(np.float32))
        b = cp.array(np.random.randn(size, size).astype(np.float32))

        # Start background sampler
        samples: list[dict[str, Any]] = []
        stop_event = threading.Event()
        start_time = time.perf_counter()
        sampler = threading.Thread(
            target=_sample_clocks,
            args=(gpu_index, samples, start_time, stop_event),
            daemon=True,
        )
        sampler.start()

        # Burn loop
        iterations = 0
        t_start = time.perf_counter()
        try:
            while (time.perf_counter() - t_start) < duration_sec:
                c = cp.dot(a, b)
                cp.cuda.Stream.null.synchronize()
                iterations += 1
        finally:
            stop_event.set()
            sampler.join(timeout=2)

        elapsed = time.perf_counter() - t_start

    return _summarize_samples(samples, elapsed, iterations, size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sustained GPU compute burn test")
    parser.add_argument("--gpu", type=int, required=True, help="GPU index")
    parser.add_argument(
        "--duration", type=int, default=30, help="Burn duration in seconds"
    )
    parser.add_argument(
        "--size", type=int, default=8192, help="Matrix size (N for NxN)"
    )
    args = parser.parse_args()

    try:
        with cp.cuda.Device(args.gpu):
            free_bytes, _ = cp.cuda.runtime.memGetInfo()
            needed = args.size * args.size * 4 * 3  # 3 matrices × float32
            if needed > free_bytes * 0.9:
                args.size = int((free_bytes * 0.9 / (4 * 3)) ** 0.5)
                args.size = (args.size // 512) * 512
                if args.size < 512:
                    print(
                        json.dumps({"error": "insufficient GPU memory for burn test"})
                    )
                    sys.exit(1)

        metrics = run_burn(args.gpu, args.size, args.duration)

        props = cp.cuda.runtime.getDeviceProperties(args.gpu)
        name = props.get("name", b"unknown")
        if isinstance(name, bytes):
            name = name.decode()

        result = {
            "benchmark": "burn",
            "gpu_model": str(name),
            "gpu_index": args.gpu,
            "precision": "n/a",
            "metrics": metrics,
        }
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
