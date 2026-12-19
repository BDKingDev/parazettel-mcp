"""Tests for scripts/installed_extras.py: which pyproject extras a venv has."""

import importlib.util
from pathlib import Path

import pytest


def _load_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "installed_extras.py"
    spec = importlib.util.spec_from_file_location("installed_extras", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extras = _load_module()

PYPROJECT = """
[project]
name = "demo"
[project.optional-dependencies]
dev = ["pytest>=7.0.0", "black>=23.0.0"]
embeddings-lite = ["fastembed>=0.4.0"]
embeddings-lite-gpu = ["fastembed-gpu>=0.4.0", "nvidia-cudnn-cu12"]
migration = ["sqlalchemy>=2.0.0"]
conditional = ["tomli; python_version < '3.11'", "Some_Pkg[extra]>=1"]
"""


@pytest.fixture
def pyproject(tmp_path: Path) -> Path:
    path = tmp_path / "pyproject.toml"
    path.write_text(PYPROJECT, encoding="utf-8")
    return path


def test_an_extra_counts_only_when_all_its_packages_are_installed(pyproject):
    installed = {"pytest", "black", "fastembed-gpu", "nvidia-cudnn-cu12"}

    assert extras.installed_extras(pyproject, installed) == [
        "dev",
        "embeddings-lite-gpu",
    ]


def test_a_partly_installed_extra_is_not_reported(pyproject):
    """fastembed-gpu without its CUDA wheels is not the gpu extra."""
    installed = {"pytest", "fastembed-gpu"}

    assert extras.installed_extras(pyproject, installed) == []


def test_names_compare_normalised_and_ignore_markers_and_extras(pyproject):
    """PEP 503: case, ``_`` and ``.`` do not distinguish package names."""
    installed = {"tomli", "some-pkg"}

    assert extras.installed_extras(pyproject, installed) == ["conditional"]


def test_no_optional_dependencies_means_no_extras(tmp_path: Path):
    path = tmp_path / "pyproject.toml"
    path.write_text('[project]\nname = "demo"\n', encoding="utf-8")

    assert extras.installed_extras(path, {"pytest"}) == []


def test_this_checkout_reports_the_dev_extra():
    """The suite itself runs from a venv synced with --extra dev."""
    repo_pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"

    assert "dev" in extras.installed_extras(repo_pyproject)
