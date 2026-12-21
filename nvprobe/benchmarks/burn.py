"""Sustained GPU compute burn benchmark — detects thermal/power throttling over time."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Any

from nvprobe.benchmarks.base import BaseBenchmark, BenchmarkResult, subprocess_env

_SMI_QUERY = (
    "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory"
)


def _parse_or_none(value: str) -> int | None:
    try:
        v = value.strip()
        if v in ("", "N/A", "Unknown", "[Not Supported]", "[N/A]"):
            return None
        return int(float(v))
    except (ValueError, TypeError):
        return None


def _sample_clocks(
    gpu_index: int,
    samples: list[dict[str, Any]],
    start_time: float,
    stop_event: threading.Event,
    interval: float = 1.0,
) -> None:
    """Background thread: sample GPU clocks/temp/power/utilization via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        f"--query-gpu={_SMI_QUERY}",
        "--format=csv,noheader,nounits",
        "-i",
        str(gpu_index),
    ]
    while not stop_event.is_set():
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            if len(parts) >= 6:
                samples.append(
                    {
                        "t": round(time.perf_counter() - start_time, 1),
                        "sm": _parse_or_none(parts[0]),
                        "mem": _parse_or_none(parts[1]),
                        "temp": _parse_or_none(parts[2]),
                        "power": _parse_or_none(parts[3]),
                        "gpu_util": _parse_or_none(parts[4]),
                        "mem_util": _parse_or_none(parts[5]),
                    }
                )
        except Exception:
            pass
        time.sleep(interval)


def _summarize_samples(
    samples: list[dict[str, Any]],
    elapsed: float,
    iterations: int,
    size: int,
) -> dict[str, Any]:
    """Compute aggregate statistics from burn time-series samples."""
    sm_clocks = [s["sm"] for s in samples if s.get("sm") is not None]
    mem_clocks = [s["mem"] for s in samples if s.get("mem") is not None]
    temps = [s["temp"] for s in samples if s.get("temp") is not None]
    powers = [s["power"] for s in samples if s.get("power") is not None]
    gpu_utils = [s["gpu_util"] for s in samples if s.get("gpu_util") is not None]
    mem_utils = [s["mem_util"] for s in samples if s.get("mem_util") is not None]

    sm_initial = sm_clocks[0] if sm_clocks else None
    sm_min = min(sm_clocks) if sm_clocks else None
    throttling = False
    if sm_initial and sm_min and sm_initial > 0:
        throttling = (sm_initial - sm_min) / sm_initial > 0.15

    return {
        "duration_sec": round(elapsed, 1),
        "iterations": iterations,
        "size": size,
        "sm_initial_mhz": sm_initial,
        "sm_min_mhz": sm_min,
        "sm_avg_mhz": round(sum(sm_clocks) / len(sm_clocks)) if sm_clocks else None,
        "mem_initial_mhz": mem_clocks[0] if mem_clocks else None,
        "mem_avg_mhz": round(sum(mem_clocks) / len(mem_clocks)) if mem_clocks else None,
        "temp_max_c": max(temps) if temps else None,
        "temp_avg_c": round(sum(temps) / len(temps)) if temps else None,
        "power_avg_w": round(sum(powers) / len(powers)) if powers else None,
        "gpu_util_avg_pct": round(sum(gpu_utils) / len(gpu_utils), 1)
        if gpu_utils
        else None,
        "gpu_util_max_pct": max(gpu_utils) if gpu_utils else None,
        "mem_util_avg_pct": round(sum(mem_utils) / len(mem_utils), 1)
        if mem_utils
        else None,
        "mem_util_max_pct": max(mem_utils) if mem_utils else None,
        "throttling_detected": throttling,
        "time_series": samples,
    }


class BurnBenchmark(BaseBenchmark):
    """Sustained matmul burn to detect clock degradation from thermal/power throttling."""

    name = "burn"
    uses_precision_batch = False

    def run_local(
        self, gpu_index: int, precision: str, batch_size: int
    ) -> BenchmarkResult:
        duration = self.params.get("duration_sec", 30)
        size = self.params.get("matrix_size", 8192)

        cmd = [
            sys.executable,
            "-m",
            "nvprobe.benchmarks._cuda.burn",
            "--gpu",
            str(gpu_index),
            "--duration",
            str(duration),
            "--size",
            str(size),
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=duration + 30,
                check=True,
                env=subprocess_env(),
            )
            data = json.loads(proc.stdout)
            if "error" in data:
                return BenchmarkResult(
                    benchmark=self.name,
                    gpu_model="unknown",
                    gpu_index=gpu_index,
                    precision=precision,
                    batch_size=batch_size,
                    success=False,
                    error=data["error"],
                )
            return BenchmarkResult(
                benchmark=self.name,
                gpu_model=data.get("gpu_model", "unknown"),
                gpu_index=gpu_index,
                precision=precision,
                batch_size=batch_size,
                metrics=data.get("metrics", {}),
                raw_output=proc.stdout,
            )
        except (
            subprocess.CalledProcessError,
            json.JSONDecodeError,
            subprocess.TimeoutExpired,
        ) as exc:
            stderr = getattr(exc, "stderr", "") or ""
            stdout = getattr(exc, "stdout", "") or ""
            error_msg = f"{exc}"
            if stdout:
                try:
                    data = json.loads(stdout)
                    if "error" in data:
                        error_msg = data["error"]
                except json.JSONDecodeError:
                    error_msg += f"\n{stdout.strip()}"
            if stderr:
                error_msg += f"\n{stderr.strip()}"
            return BenchmarkResult(
                benchmark=self.name,
                gpu_model="unknown",
                gpu_index=gpu_index,
                precision=precision,
                batch_size=batch_size,
                success=False,
                error=error_msg,
            )

    def build_slurm_script(
        self, gpu_index: int, precision: str, batch_size: int
    ) -> str:
        duration = self.params.get("duration_sec", 30)
        size = self.params.get("matrix_size", 8192)
        return f"""export CUDA_VISIBLE_DEVICES={gpu_index}

python3 -m nvprobe.benchmarks._cuda.burn \\
    --gpu 0 \\
    --duration {duration} \\
    --size {size}
"""
