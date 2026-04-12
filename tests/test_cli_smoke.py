import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("args", "expected_text"),
    [
        (["--help"], "Azul CLI"),
        (["play", "--help"], "Play Azul games"),
        (["train", "--help"], "Train a DQN model"),
        (["visualize", "--help"], "Visualize training results"),
    ],
)
def test_cli_help_smoke(args, expected_text):
    result = subprocess.run(
        [sys.executable, "-m", "azul.cli", *args],
        capture_output=True,
        text=True,
    )

    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0
    assert expected_text in output


def test_cli_version_uses_pyproject_version():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())
    expected_version = pyproject["project"]["version"]
    result = subprocess.run(
        [sys.executable, "-m", "azul.cli", "--version"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.strip() == f"azul {expected_version}"
