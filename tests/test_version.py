"""Tests that the package version has a single source of truth."""

from pathlib import Path

from nvprobe import __version__


def test_pyproject_reads_version_from_package() -> None:
    """pyproject must derive its version from nvprobe.__version__ (no drift)."""
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'dynamic = ["version"]' in pyproject
    assert 'version = {attr = "nvprobe.__version__"}' in pyproject
    assert f'version = "{__version__}"' not in pyproject
