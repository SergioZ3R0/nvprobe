"""Tests for GPU utilization monitoring in the burn benchmark."""

import json
import threading
from unittest.mock import MagicMock, patch

from nvprobe.benchmarks._cuda.burn import (
    _SMI_QUERY,
    _sample_clocks,
    _summarize_samples,
)
from nvprobe.benchmarks.burn import BurnBenchmark
from nvprobe.reporter import _chart_utilization


def test_smi_query_includes_utilization() -> None:
    """nvidia-smi query should request both GPU and memory utilization."""
    assert "utilization.gpu" in _SMI_QUERY
    assert "utilization.memory" in _SMI_QUERY


def test_sample_clocks_parses_utilization() -> None:
    """_sample_clocks should parse gpu_util and mem_util from nvidia-smi output."""
    samples: list[dict] = []
    stop_event = threading.Event()

    with (
        patch("nvprobe.benchmarks._cuda.burn.subprocess.run") as mock_run,
        patch("nvprobe.benchmarks._cuda.burn.time.sleep") as mock_sleep,
    ):
        mock_run.return_value = MagicMock(
            stdout="2520, 10501, 62, 215, 98, 45\n"
        )
        mock_sleep.side_effect = lambda _: stop_event.set()
        _sample_clocks(0, samples, 0.0, stop_event, interval=1.0)

    assert len(samples) == 1
    sample = samples[0]
    assert sample["sm"] == 2520
    assert sample["mem"] == 10501
    assert sample["temp"] == 62
    assert sample["power"] == 215
    assert sample["gpu_util"] == 98
    assert sample["mem_util"] == 45

    args, _ = mock_run.call_args
    cmd = args[0]
    assert any(
        "utilization.gpu" in part
        and "utilization.memory" in part
        and "clocks.sm" in part
        for part in cmd
    )


def test_summarize_samples_utilization_averages() -> None:
    """_summarize_samples should compute avg/max utilization percentages."""
    samples = [
        {
            "t": 0.0,
            "sm": 2520,
            "mem": 10501,
            "temp": 60,
            "power": 200,
            "gpu_util": 98,
            "mem_util": 45,
        },
        {
            "t": 1.0,
            "sm": 2400,
            "mem": 10501,
            "temp": 70,
            "power": 210,
            "gpu_util": 96,
            "mem_util": 47,
        },
    ]

    res = _summarize_samples(samples, elapsed=10.0, iterations=5, size=4096)

    assert res["gpu_util_avg_pct"] == 97.0
    assert res["gpu_util_max_pct"] == 98
    assert res["mem_util_avg_pct"] == 46.0
    assert res["mem_util_max_pct"] == 47
    assert res["duration_sec"] == 10.0
    assert res["iterations"] == 5
    assert len(res["time_series"]) == 2


def test_summarize_samples_without_utilization() -> None:
    """Samples lacking utilization fields should yield None (backward compat)."""
    samples = [
        {
            "t": 0.0,
            "sm": 2520,
            "mem": 10501,
            "temp": 60,
            "power": 200,
        }
    ]

    res = _summarize_samples(samples, elapsed=5.0, iterations=3, size=2048)

    assert res["gpu_util_avg_pct"] is None
    assert res["gpu_util_max_pct"] is None
    assert res["mem_util_avg_pct"] is None
    assert res["mem_util_max_pct"] is None
    assert res["sm_avg_mhz"] == 2520


def test_burn_benchmark_passes_utilization_metrics() -> None:
    """BurnBenchmark should expose utilization metrics from the subprocess JSON."""
    fake_output = json.dumps(
        {
            "benchmark": "burn",
            "gpu_model": "NVIDIA GeForce RTX 4070",
            "gpu_index": 0,
            "precision": "n/a",
            "metrics": {
                "duration_sec": 15.0,
                "iterations": 100,
                "size": 8192,
                "gpu_util_avg_pct": 97.5,
                "gpu_util_max_pct": 99,
                "mem_util_avg_pct": 46.0,
                "mem_util_max_pct": 48,
                "time_series": [
                    {"t": 0.0, "gpu_util": 97, "mem_util": 45},
                ],
            },
        }
    )

    with patch("nvprobe.benchmarks.burn.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(stdout=fake_output, returncode=0)
        bench = BurnBenchmark({"duration_sec": 15, "matrix_size": 8192})
        result = bench.run_local(gpu_index=0, precision="n/a", batch_size=1)

    assert result.success is True
    assert result.metrics["gpu_util_avg_pct"] == 97.5
    assert result.metrics["gpu_util_max_pct"] == 99
    assert result.metrics["mem_util_avg_pct"] == 46.0
    assert result.metrics["mem_util_max_pct"] == 48


def test_chart_utilization_renders() -> None:
    """_chart_utilization should render a canvas with GPU and memory utilization."""
    results = [
        {
            "benchmark": "burn",
            "gpu_index": 0,
            "success": True,
            "metrics": {
                "time_series": [
                    {"t": 0.0, "gpu_util": 95, "mem_util": 40},
                    {"t": 1.0, "gpu_util": 97, "mem_util": 42},
                ]
            },
        }
    ]

    html = _chart_utilization(results)

    assert "ch-util" in html
    assert "GPU 0 Utilization (%)" in html
    assert "GPU 0 Memory Utilization (%)" in html
    assert "95" in html
    assert "97" in html


def test_chart_utilization_empty_without_burn() -> None:
    """_chart_utilization should return empty string when there is no data."""
    assert _chart_utilization([]) == ""
    assert (
        _chart_utilization(
            [{"benchmark": "bandwidth", "gpu_index": 0, "success": True, "metrics": {}}]
        )
        == ""
    )
