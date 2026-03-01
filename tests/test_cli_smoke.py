import subprocess
import sys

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
