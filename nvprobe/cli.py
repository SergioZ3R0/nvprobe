"""CLI entry point for nvProbe."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from nvprobe import __version__

app = typer.Typer(
    name="nvprobe",
    help="nvProbe — run CUDA workloads, generate reports, compare hardware.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
console = Console()


@app.command()
def run(
    config: Path = typer.Option(
        Path("nvprobe/configs/local.yaml"),
        "--config",
        "-c",
        help="YAML config file defining the test matrix.",
        dir_okay=False,
        readable=True,
    ),
    output: Path = typer.Option(
        Path("nvprobe/results"),
        "--output",
        "-o",
        help="Directory for raw results (JSON/CSV).",
    ),
    local: bool = typer.Option(
        False,
        "--local",
        "-l",
        help="Run locally on this machine (no Slurm).",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show what would run without executing.",
    ),
) -> None:
    """Run benchmarks defined in a config file."""
    from nvprobe.runner import run_benchmarks

    if not config.exists():
        console.print(f"[red]Config file not found:[/red] {config}")
        console.print(
            "Run [bold]nvprobe init[/bold] to generate default configs, or specify a custom config with --config."
        )
        raise typer.Exit(1)

    console.print(f"[bold green]nvprobe v{__version__}[/bold green]")
    console.print(f"Config:  {config}")
    console.print(f"Output:  {output}")
    console.print(f"Local:   {local}")
    console.print(f"Dry run: {dry_run}")
    console.print()

    run_benchmarks(config, output, local=local, dry_run=dry_run)


@app.command()
def report(
    results: Path = typer.Option(
        Path("nvprobe/results"),
        "--results",
        "-r",
        help="Directory containing benchmark results.",
    ),
    output: Path = typer.Option(
        Path("nvprobe/reports"),
        "--output",
        "-o",
        help="Directory for generated HTML reports.",
    ),
    title: str | None = typer.Option(
        None,
        "--title",
        "-t",
        help="Report title.",
    ),
    run_id: int | None = typer.Option(
        None,
        "--run-id",
        help="Generate report for a specific run (default: latest).",
    ),
) -> None:
    """Generate an HTML report from benchmark results."""
    from nvprobe.reporter import generate_report

    console.print(f"[bold green]Generating report from {results}[/bold green]")
    generate_report(results, output, title=title, run_id=run_id)


@app.command()
def compare(
    results_a: Path = typer.Option(
        None,
        "--a",
        help="First result set directory (baseline).",
    ),
    results_b: Path = typer.Option(
        None,
        "--b",
        help="Second result set directory (comparison).",
    ),
    a_run: int | None = typer.Option(
        None,
        "--a-run",
        help="Run ID for baseline (uses same DB as --b-run).",
    ),
    b_run: int | None = typer.Option(
        None,
        "--b-run",
        help="Run ID for comparison (uses same DB as --a-run).",
    ),
    results: Path = typer.Option(
        Path("nvprobe/results"),
        "--results",
        "-r",
        help="Results directory for same-DB comparison.",
    ),
    output: Path = typer.Option(
        Path("nvprobe/reports"),
        "--output",
        "-o",
        help="Directory for comparison report.",
    ),
) -> None:
    """Compare two result sets side-by-side.

    Use --a and --b to compare two directories with separate databases.
    Use --a-run and --b-run to compare two runs within the same database.
    """
    from nvprobe.reporter import generate_comparison

    if a_run is not None and b_run is not None:
        console.print(
            f"[bold green]Comparing run {a_run} vs run {b_run} in {results}[/bold green]"
        )
        generate_comparison(
            None, None, output, db_path=results, run_id_a=a_run, run_id_b=b_run
        )
    elif results_a is None or results_b is None:
        console.print("[red]Either --a/--b or --a-run/--b-run must be provided[/red]")
        raise typer.Exit(1)
    else:
        console.print(f"[bold green]Comparing {results_a} vs {results_b}[/bold green]")
        generate_comparison(results_a, results_b, output)


@app.command()
def list(
    results: Path = typer.Option(
        Path("nvprobe/results"),
        "--results",
        "-r",
        help="Results directory.",
    ),
) -> None:
    """List all stored benchmark runs."""
    import json

    from nvprobe.db import Database

    db_path = results / "benchmarks.db"
    if not db_path.exists():
        console.print(f"[red]No benchmarks.db found in {results}[/red]")
        raise typer.Exit(1)

    with Database(db_path) as db:
        runs = db.get_runs()
        if not runs:
            console.print("[dim]No runs found.[/dim]")
            return

        console.print(f"[bold]Runs in {results}/benchmarks.db:[/bold]")
        for r in runs:
            gpu_count = 0
            env = r.get("environment")
            if env and isinstance(env, str):
                try:
                    env_data = json.loads(env)
                    gpu_count = len(env_data.get("gpus", []))
                except Exception:
                    pass
            console.print(
                f"  [bold cyan]#{r['id']}[/bold cyan]  {r['name']:25s}  "
                f"{r['created_at'][:19]:19s}  {gpu_count} GPU(s)"
            )


@app.command()
def env() -> None:
    """Show detected GPU environment (driver, CUDA, GPUs)."""
    from nvprobe.runner import detect_environment

    info = detect_environment()
    for key, value in info.items():
        console.print(f"[bold]{key}[/bold]: {value}")


@app.command()
def version() -> None:
    """Print version and exit."""
    console.print(f"nvprobe v{__version__}")


# ---------------------------------------------------------------------------
# Core logic (called by both standalone commands and `setup`)
# ---------------------------------------------------------------------------


def _do_init(force: bool = False) -> None:
    """Generate default config files under nvprobe/ working directory."""
    import shutil as _shutil

    configs_src = Path(__file__).parent / "configs"
    base = Path("nvprobe")
    dest = base / "configs"

    if dest.exists() and not force:
        console.print(
            "[yellow]nvprobe/configs/ already exists. Use --force to overwrite.[/yellow]"
        )
        return

    dest.mkdir(parents=True, exist_ok=True)
    for src in configs_src.glob("*.yaml"):
        dst = dest / src.name
        if dst.exists() and not force:
            console.print(f"  [dim]skip {dst.name}[/dim]")
        else:
            _shutil.copy2(src, dst)
            console.print(f"  [green]{dst}[/green]")

    # Create results and reports directories
    (base / "results").mkdir(exist_ok=True)
    (base / "reports").mkdir(exist_ok=True)

    console.print(f"\n[green]Project structure created in {base}/[/green]")
    console.print(f"  {base}/configs/   — YAML config files")
    console.print(f"  {base}/results/   — benchmark results (SQLite, CSV, JSON)")
    console.print(f"  {base}/reports/   — HTML reports + logo")
    console.print()
    console.print("Edit [bold]nvprobe/configs/local.yaml[/bold] then run:")
    console.print("  nvprobe run --config nvprobe/configs/local.yaml --local")


def _detect_cuda_major() -> str | None:
    """Detect CUDA major version via nvcc or nvidia-smi."""
    import shutil
    import subprocess

    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            out = subprocess.run(
                [nvcc, "--version"],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in out.stdout.splitlines():
                if "release" in line:
                    ver = line.split("release")[-1].strip().rstrip(",").split(",")[0]
                    return ver.split(".")[0]
        except Exception:
            pass
    # Fallback: try nvidia-smi to get driver version, assume CUDA >= driver
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        ver = out.stdout.strip()
        if ver:
            major = ver.split(".")[0]
            # Rough CUDA version from driver: R535 → CUDA 12, R525 → CUDA 11, etc.
            # This is not exact but good enough for choosing tarball variant
            return "12" if int(major) >= 535 else "11"
    except Exception:
        pass
    return None


def _detect_mpi_variant() -> str:
    """Detect MPI implementation: 'mpich' (or ABI-compatible) vs 'openmpi'.

    Returns 'openmpi' if mpirun reports Open MPI, 'mpich' otherwise.
    """
    import os
    import shutil
    import subprocess

    for mpi_name in ("mpirun", "srun"):
        mpi_bin = shutil.which(mpi_name)
        if mpi_bin:
            try:
                out = subprocess.run(
                    [mpi_bin, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                combined = (out.stdout + out.stderr).lower()
                if "open mpi" in combined or "openmpi" in combined:
                    return "openmpi"
            except Exception:
                pass
    # Also check common env vars for hints
    for var in ("OPAL_PREFIX", "OMPI_COMM_WORLD_SIZE"):
        val = os.environ.get(var, "")
        if "openmpi" in val.lower() or (var == "OMPI_COMM_WORLD_SIZE" and val):
            return "openmpi"
    return "mpich"


def _do_setup_tools(
    force: bool = False, cuda_version: str | None = None, mpi_variant: str | None = None
) -> None:
    """Download and install HPL, HPCG, MLPerf locally to ~/.nvprobe/tools/."""
    import os
    import platform
    import shutil
    import tarfile
    import tempfile
    import urllib.request

    from nvprobe.benchmarks.base import _ensure_pip_package

    # Auto-detect CUDA version if not provided
    if cuda_version is None:
        cuda_version = _detect_cuda_major() or "12"
    # Auto-detect MPI variant if not provided
    if mpi_variant is None:
        mpi_variant = _detect_mpi_variant()

    tools_dir = Path.home() / ".nvprobe" / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)

    arch = "x86_64" if platform.machine() == "x86_64" else "aarch64"
    nvidia_version = "26.02.02"
    tarball_name = f"nvidia_hpc_benchmarks_{mpi_variant}-linux-{arch}-{nvidia_version}-archive.tar.xz"
    base_url = (
        "https://developer.download.nvidia.com/compute/nvidia-hpc-benchmarks"
        f"/redist/nvidia_hpc_benchmarks_{mpi_variant}/linux-{arch}"
    )

    benchmarks = {
        "HPL": ("hpl-linux-{arch}/xhpl", "xhpl"),
        "HPCG": ("hpcg-linux-{arch}/xhpcg", "xhpcg"),
    }

    def _build_internal_path(cuda_dir: str, template: str) -> str:
        prefix = (
            f"nvidia_hpc_benchmarks_{mpi_variant}-linux-{arch}-{nvidia_version}-archive"
        )
        return f"{prefix}/{cuda_dir}/{template.format(arch=arch)}"

    for label, (internal_path, final_name) in benchmarks.items():
        target = tools_dir / final_name
        if target.exists() and not force:
            console.print(f"[dim]{label} already installed: {target}[/dim]")

    # Check if we need to download anything
    needed = {
        label: (internal_path, final_name)
        for label, (internal_path, final_name) in benchmarks.items()
        if not (tools_dir / final_name).exists() or force
    }
    if not needed:
        return

    console.print("[bold]Downloading NVIDIA HPC Benchmarks...[/bold]")
    tarball_url = f"{base_url}/{tarball_name}"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tarball_path = Path(tmp) / tarball_name
            console.print(f"  {tarball_name} (~300 MB)...")
            urllib.request.urlretrieve(tarball_url, tarball_path)

            console.print("  Extracting...")
            with tarfile.open(tarball_path, "r:xz") as tar:
                # Discover available CUDA variants in the tarball
                cuda_dirs: list[str] = []
                for member in tar.getmembers():
                    parts = member.name.split("/")
                    if len(parts) >= 3 and parts[0].startswith("nvidia_hpc_benchmarks"):
                        dirname = parts[1]
                        if dirname.startswith("cuda") and dirname not in cuda_dirs:
                            cuda_dirs.append(dirname)
                cuda_dirs.sort(reverse=True)  # prefer newest

                if not cuda_dirs:
                    console.print(
                        "  [yellow]No CUDA variants found in tarball[/yellow]"
                    )
                    return

                # Pick the best CUDA variant: prefer exact match, then fallback
                cuda_target = f"cuda{cuda_version}"
                if cuda_target in cuda_dirs:
                    selected_cuda = cuda_target
                else:
                    # Fallback to the latest available variant
                    selected_cuda = cuda_dirs[0]
                    if cuda_target != selected_cuda:
                        console.print(
                            f"  [yellow]CUDA {cuda_version} variant not found in tarball, "
                            f"using {selected_cuda} instead[/yellow]"
                        )

                console.print(f"  [dim]Using CUDA variant: {selected_cuda}[/dim]")

                for label, (template, final_name) in needed.items():
                    internal_path = _build_internal_path(selected_cuda, template)
                    try:
                        member = tar.getmember(internal_path)
                        member.name = final_name
                        tar.extract(member, path=str(tools_dir))
                        (tools_dir / final_name).chmod(0o755)
                        console.print(
                            f"  [green]{label}: {tools_dir / final_name}[/green]"
                        )
                    except KeyError:
                        console.print(
                            f"  [yellow]{label} binary not found in tarball ({internal_path})[/yellow]"
                        )
    except Exception as exc:
        console.print(f"  [yellow]Download failed: {exc}[/yellow]")
        if "404" in str(exc) or "HTTP Error" in str(exc):
            console.print(f"  [dim]Check: {tarball_url}[/dim]")

    mlperf_cmd = shutil.which("cr") or shutil.which("cmx")
    if mlperf_cmd:
        console.print(f"[dim]MLPerf CLI found: {mlperf_cmd}[/dim]")
    else:
        # Also check ~/.local/bin
        local_bin = os.path.expanduser("~/.local/bin")
        for name in ("cr", "cmx"):
            path = os.path.join(local_bin, name)
            if os.path.isfile(path) and os.access(path, os.X_OK):
                mlperf_cmd = path
                break
        if mlperf_cmd:
            console.print(f"[dim]MLPerf CLI found: {mlperf_cmd}[/dim]")
        else:
            console.print("[dim]MLPerf not installed (optional)[/dim]")
            console.print("  [dim]To enable: pip install --user cmx4mlperf[/dim]")

    # --- Step: Auto-install NCCL (best-effort) ---
    nccl_pkg = f"nvidia-nccl-cu{cuda_version}"
    console.print("\n[bold]Step: NCCL runtime library[/bold]")
    if _ensure_pip_package(nccl_pkg):
        console.print(f"  [green]{nccl_pkg} ready[/green]")
    else:
        console.print(f"  [yellow]Could not install {nccl_pkg}[/yellow]")
        console.print(
            f"  [dim]To install manually: pip install --user {nccl_pkg}[/dim]"
        )

    # --- Step: Auto-install cuDNN (best-effort) ---
    cudnn_pkg = f"nvidia-cudnn-cu{cuda_version}"
    console.print("\n[bold]Step: cuDNN runtime library[/bold]")
    if _ensure_pip_package(cudnn_pkg):
        console.print(f"  [green]{cudnn_pkg} ready[/green]")
    else:
        console.print(f"  [yellow]Could not install {cudnn_pkg}[/yellow]")
        console.print(
            f"  [dim]To install manually: pip install --user {cudnn_pkg}[/dim]"
        )

    # --- Step: Auto-install NVSHMEM (best-effort) ---
    nvshmem_pkg = f"nvidia-nvshmem-cu{cuda_version}"
    console.print("\n[bold]Step: NVSHMEM runtime library[/bold]")
    if _ensure_pip_package(nvshmem_pkg):
        console.print(f"  [green]{nvshmem_pkg} ready[/green]")
    else:
        console.print(f"  [yellow]Could not install {nvshmem_pkg}[/yellow]")
        console.print(
            f"  [dim]To install manually: pip install --user {nvshmem_pkg}[/dim]"
        )

    path_add = str(tools_dir)
    console.print(f"\n[bold]Tools installed to: {tools_dir}[/bold]")
    console.print("Add to your shell profile:")
    console.print(f'  export PATH="{path_add}:$PATH"')
    console.print("Or run benchmarks with 'binary' param pointing to the full path.")


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def init(
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite existing configs."
    ),
) -> None:
    """Generate default config files in the current directory."""
    _do_init(force=force)


@app.command()
def setup_tools(
    force: bool = typer.Option(
        False, "--force", "-f", help="Re-download even if already installed."
    ),
) -> None:
    """Download and install HPL, HPCG, MLPerf locally to ~/.nvprobe/tools/."""
    _do_setup_tools(force=force)  # cuda_version auto-detected inside


@app.command()
def setup(
    force: bool = typer.Option(False, "--force", "-f", help="Force reinstall."),
) -> None:
    """Full setup: install cupy[ctk], download HPL/HPCG, generate configs."""
    import shutil
    import subprocess

    console.print(f"[bold green]nvprobe v{__version__} — full setup[/bold green]\n")

    # --- Step 1: Detect CUDA and install cupy ---
    console.print("[bold]Step 1: Detect CUDA[/bold]")
    cuda_ver = None
    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            out = subprocess.run(
                [nvcc, "--version"],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in out.stdout.splitlines():
                if "release" in line:
                    cuda_ver = (
                        line.split("release")[-1].strip().rstrip(",").split(",")[0]
                    )
                    break
        except Exception:
            pass

    if not cuda_ver:
        try:
            subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
            console.print("  [yellow]nvcc not found (nvidia-smi present)[/yellow]")
            console.print(
                "  [dim]Install CUDA toolkit for automatic cupy detection[/dim]"
            )
        except Exception:
            console.print("  [yellow]No CUDA detected. Skipping cupy install.[/yellow]")
            console.print(
                "  [dim]Install CUDA toolkit, then run: nvprobe setup-tools[/dim]"
            )
            return

    if cuda_ver:
        cuda_major = cuda_ver.split(".")[0]
        py_ver = f"{sys.version_info.major}{sys.version_info.minor}"
        cupy_pkg = f"cupy-cuda{cuda_major}x"
        console.print(f"  CUDA: {cuda_ver} | Python: {py_ver} | Package: {cupy_pkg}")

        # Check if installed cupy matches current CUDA version
        cupy_ok = False
        found_cupy_packages: list[str] = []
        try:
            import importlib.metadata

            for dist in importlib.metadata.distributions():
                name = dist.metadata["Name"]
                if name and name.startswith("cupy-cuda"):
                    found_cupy_packages.append(name)
                    if name == cupy_pkg:
                        cupy_ok = True
                    else:
                        console.print(
                            f"  [yellow]CUDA version mismatch! {name} vs needed {cupy_pkg}[/yellow]"
                        )
            if len(found_cupy_packages) > 1:
                console.print(
                    f"  [yellow]Multiple cupy-cuda packages detected: {', '.join(found_cupy_packages)}. "
                    f"Consider uninstalling the mismatched one(s): "
                    f"pip uninstall {' '.join(p for p in found_cupy_packages if p != cupy_pkg)}"
                    f"[/yellow]"
                )
        except Exception:
            pass

        if not cupy_ok:
            try:
                import cupy  # noqa: F401

                cupy_ok = True
            except ImportError:
                pass

        if cupy_ok:
            console.print("  [dim]cupy OK[/dim]")
        else:
            console.print(f"  Installing {cupy_pkg}[ctk]...")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--user",
                        f"{cupy_pkg}[ctk]",
                    ],
                    check=True,
                )
                console.print(f"  [green]{cupy_pkg}[ctk] installed[/green]")
            except Exception as exc:
                console.print(f"  [yellow]cupy install failed: {exc}[/yellow]")

    # --- Step 2: Download HPL/HPCG/MLPerf ---
    console.print("\n[bold]Step 2: Install HPL, HPCG, MLPerf[/bold]")
    _do_setup_tools(force=force, cuda_version=cuda_major if cuda_ver else None)

    # --- Step 3: Generate configs ---
    console.print("\n[bold]Step 3: Generate configs[/bold]")
    _do_init(force=force)


@app.command(name="slurm")
def slurm_cmd(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="YAML config file.",
        exists=True,
        dir_okay=False,
        readable=True,
    ),
    output: Path = typer.Option(
        Path("nvprobe/results"),
        "--output",
        "-o",
        help="Output directory.",
    ),
    action: str = typer.Option(
        "generate",
        "--action",
        "-a",
        help="Action: generate, submit, monitor, collect, or full (all steps).",
    ),
) -> None:
    """Manage Slurm jobs: generate scripts, submit, monitor, collect results."""
    from nvprobe.config import load_config
    from nvprobe.slurm import SlurmManager

    config_data = load_config(config)
    manager = SlurmManager(config_data, output)

    if action in ("generate", "full"):
        scripts = manager.generate_scripts()

    if action in ("submit", "full"):
        if action == "submit":
            scripts = list(manager.scripts_dir.glob("*.sh"))
        manager.submit_all(scripts)

    if action in ("monitor", "full"):
        manager.monitor()

    if action in ("collect", "full"):
        results = manager.collect_results()
        console.print(
            f"[green]Collected results from {results.get('nodes', 0)} node(s)[/green]"
        )


@app.command(name="config")
def config_validate(
    config: Path = typer.Option(
        Path("nvprobe/configs/local.yaml"),
        "--config",
        "-c",
        help="YAML config file to validate.",
    ),
) -> None:
    """Validate a config file."""
    from nvprobe.config import load_config

    if not config.exists():
        console.print(f"[red]Config file not found:[/red] {config}")
        raise typer.Exit(1)

    try:
        cfg = load_config(config)
        benchmarks = [b.name for b in cfg.benchmarks]
        console.print(f"[green]Config valid[/green] — {config}")
        console.print(f"  Name:        {cfg.name}")
        console.print(f"  Precisions:  {', '.join(cfg.precisions)}")
        console.print(f"  Batch sizes: {', '.join(str(b) for b in cfg.batch_sizes)}")
        console.print(
            f"  Benchmarks:  {', '.join(benchmarks) if benchmarks else 'none'}"
        )
        console.print(
            f"  Slurm:       {'enabled' if cfg.slurm.enabled else 'disabled'}"
        )
    except Exception as exc:
        console.print(f"[red]Config invalid:[/red] {exc}")
        raise typer.Exit(1)


@app.command()
def score(
    name: str = typer.Option(
        "accelerator",
        "--name",
        "-n",
        help="Accelerator name for display.",
    ),
    bandwidth: float = typer.Option(
        ...,
        "--bandwidth",
        "-b",
        help="Sustained memory bandwidth in GB/s.",
    ),
    compute: str = typer.Option(
        ...,
        "--compute",
        "-c",
        help="Compute throughput per precision (e.g., fp32=51,fp16=102,fp8=204).",
    ),
) -> None:
    """Calculate AI accelerator performance score."""
    from nvprobe.benchmarks.score import calculate_h100_baseline, score_accelerator

    # Parse compute string: "fp32=51,fp16=102" -> {"fp32": 51.0, "fp16": 102.0}
    compute_by_precision: dict[str, float] = {}
    for item in compute.split(","):
        if "=" in item:
            prec, val = item.split("=", 1)
            try:
                compute_by_precision[prec.strip()] = float(val.strip())
            except ValueError:
                console.print(f"[red]Invalid compute value:[/red] {item}")
                raise typer.Exit(1)

    if not compute_by_precision:
        console.print("[red]No compute values provided.[/red]")
        raise typer.Exit(1)

    # Calculate H100 baseline dynamically
    baseline_gp = calculate_h100_baseline()
    result = score_accelerator(name, bandwidth, compute_by_precision, baseline_gp)

    # Display results
    console.print(f"\n[bold green]AI Accelerator Score: {result.name}[/bold green]\n")
    console.print(f"Memory Bandwidth:     {result.bandwidth_gbs:.1f} GB/s")
    console.print(f"Global Performance:   {result.global_performance:.4f}")
    console.print(f"Normalized Score:     {result.normalized_score:.4f} (H100 = 1.00)")
    console.print(f"H100 Baseline GP:     {baseline_gp:.4f}")

    console.print("\n[bold]Per-Precision Breakdown:[/bold]")
    console.print(
        f"{'Precision':<10} {'TFLOPS':<12} {'I_stream':<10} {'Weight':<10} {'P[p]':<12} {'Weighted':<12}"
    )
    console.print("-" * 66)

    for p in sorted(result.precisions.values(), key=lambda x: x.weight, reverse=True):
        console.print(
            f"{p.precision:<10} {p.compute_tflops:<12.1f} {p.i_stream:<10.3f} "
            f"{p.weight:<10.4f} {p.performance_score:<12.4f} {p.weighted_score:<12.4f}"
        )


if __name__ == "__main__":
    app()
