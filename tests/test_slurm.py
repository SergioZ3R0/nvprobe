"""Tests for Slurm workflow: script generation, database merge, and env setup."""

import json
import os
from pathlib import Path

from nvprobe.benchmarks import base
from nvprobe.benchmarks.base import BenchmarkResult
from nvprobe.config import load_config
from nvprobe.db import Database
from nvprobe.slurm import SlurmManager, merge_databases


def _write_node(
    root: Path,
    name: str,
    gpu_model: str,
    benchmark: str,
    elapsed: float,
) -> None:
    node_dir = root / name
    node_dir.mkdir()
    gpus = [{"index": 0, "model": gpu_model}]
    db = Database(node_dir / "benchmarks.db")
    db.init()
    run_id = db.create_run("node-run", "node run", {"gpus": gpus})
    db.insert_result(
        run_id,
        BenchmarkResult(
            benchmark=benchmark,
            gpu_model=gpu_model,
            gpu_index=0,
            precision="fp32",
            batch_size=1,
            metrics={"gflops": 123.4},
        ),
        elapsed,
    )
    db.close()
    env = {
        "hostname": name,
        "driver_version": "600.00",
        "cuda_version": "13.0",
        "kernel": "linux",
        "gpus": gpus,
    }
    (node_dir / "environment.json").write_text(json.dumps(env), encoding="utf-8")


def test_merge_databases_copies_results_and_elapsed_seconds(tmp_path: Path) -> None:
    """Merged DB must re-index GPUs and keep the elapsed_seconds column."""
    _write_node(tmp_path, "node_0", "RTX 4070", "bandwidth", 1.5)
    _write_node(tmp_path, "node_1", "RTX 4090", "stream", 2.5)
    merged_db = tmp_path / "benchmarks.db"

    env = merge_databases(tmp_path, merged_db, "merged-run", "desc")

    assert env["gpus"][0]["model"].endswith("(node_0)")
    assert env["gpus"][1]["model"].endswith("(node_1)")
    with Database(merged_db) as db:
        runs = db.get_runs()
        assert len(runs) == 1
        assert runs[0]["name"] == "merged-run"
        results = db.get_results(runs[0]["id"])
    assert len(results) == 2
    by_bench = {r["benchmark"]: r for r in results}
    assert by_bench["bandwidth"]["gpu_index"] == 0
    assert by_bench["stream"]["gpu_index"] == 1
    assert by_bench["bandwidth"]["elapsed_seconds"] == 1.5
    assert by_bench["stream"]["elapsed_seconds"] == 2.5


def test_generate_scripts_writes_sbatch_script(tmp_path: Path) -> None:
    """Generated Slurm script must include partition, GPUs and local run args."""
    config_path = tmp_path / "lab.yaml"
    config_path.write_text(
        """name: lab
slurm:
  enabled: true
  partition: gpu
  nodes: 1
  gpus_per_node: 1
  time_limit: "00:10:00"
benchmarks:
  - name: bandwidth
""",
        encoding="utf-8",
    )
    cfg = load_config(config_path)
    manager = SlurmManager(cfg, tmp_path / "out")

    scripts = manager.generate_scripts()

    assert len(scripts) == 1
    script = scripts[0].read_text(encoding="utf-8")
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --gpus=1" in script
    assert "#SBATCH --time=00:10:00" in script
    assert "python3 -m nvprobe.cli run" in script
    assert "--local" in script
    assert (tmp_path / "out" / "cluster_config.yaml").exists()


def test_subprocess_env_preserves_library_priority(monkeypatch) -> None:
    """New CUDA lib dirs must keep their order instead of being reversed."""
    monkeypatch.setenv(
        "LD_LIBRARY_PATH", os.pathsep.join(["/usr/lib64", "/usr/local/nvidia/lib64"])
    )
    monkeypatch.setattr(base, "_find_cupy_cuda_libs", lambda: ["/cupy/libs"])
    monkeypatch.setattr(
        base,
        "_find_system_cuda_libs",
        lambda: ["/usr/lib64", "/usr/local/cuda/compat"],
    )
    monkeypatch.setattr(base, "_find_nccl_libs", lambda: [])
    monkeypatch.setattr(base, "_find_cudnn_libs", lambda: [])
    monkeypatch.setattr(base, "_find_nvshmem_libs", lambda: [])
    monkeypatch.setattr(base, "_find_cudnn_root", lambda: "")
    monkeypatch.setattr(base.shutil, "which", lambda name: None)

    env = base.subprocess_env()
    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)

    assert parts[-1] == "/usr/local/cuda/compat"
    assert parts.index("/usr/lib64") < parts.index("/usr/local/cuda/compat")
    assert parts.index("/cupy/libs") < parts.index("/usr/local/nvidia/lib64")
