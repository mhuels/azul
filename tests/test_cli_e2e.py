import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _dict_key_paths(value, prefix: str = "") -> set[str]:
    """Collect all dictionary key paths using dot notation."""
    if not isinstance(value, dict):
        return set()

    paths: set[str] = set()
    for key, nested in value.items():
        key_path = f"{prefix}.{key}" if prefix else key
        paths.add(key_path)
        paths.update(_dict_key_paths(nested, key_path))
    return paths


@pytest.mark.slow
def test_azul_train(tmp_path: Path):
    models_dir = tmp_path / "models"
    env = os.environ.copy()
    env["AZUL_MODELS_DIR"] = str(models_dir)

    result = subprocess.run(
        [sys.executable, "-m", "azul.cli", "train", "--debug"],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )

    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output

    keras_files = list(models_dir.glob("*.keras"))
    json_files = list(models_dir.glob("*.json"))

    assert len(keras_files) >= 2  # last + best
    assert any(p.stem.endswith("_best") for p in keras_files)
    assert len(json_files) >= 1

    latest_json_file = max(json_files, key=lambda p: p.stat().st_mtime)
    expected_json_file = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.json")

    actual_data = json.loads(latest_json_file.read_text(encoding="utf-8"))
    expected_data = json.loads(expected_json_file.read_text(encoding="utf-8"))

    assert _dict_key_paths(actual_data) == _dict_key_paths(expected_data)


@pytest.mark.slow
def test_azul_play(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    source_model = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.keras")
    target_model = models_dir / source_model.name
    shutil.copy2(source_model, target_model)

    env = os.environ.copy()
    env["AZUL_MODELS_DIR"] = str(models_dir)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            "dqn:dev",
            "--p2",
            "naive",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_with_explicit_p1_dqn_model(tmp_path: Path):
    source_model = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.keras")
    target_model = tmp_path / "p1.keras"
    shutil.copy2(source_model, target_model)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            f"dqn:{target_model}",
            "--p2",
            "naive",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_with_explicit_models_for_both_players(tmp_path: Path):
    source_model = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.keras")
    p1_model = tmp_path / "p1.keras"
    p2_model = tmp_path / "p2.keras"
    shutil.copy2(source_model, p1_model)
    shutil.copy2(source_model, p2_model)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            f"dqn:{p1_model}",
            "--p2",
            f"dqn:{p2_model}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_with_registered_model_alias_v5():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            "dqn:v5",
            "--p2",
            "naive",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_with_dev_model_alias(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    source_model = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.keras")
    target_model = models_dir / source_model.name
    shutil.copy2(source_model, target_model)

    env = os.environ.copy()
    env["AZUL_MODELS_DIR"] = str(models_dir)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            "dqn:dev",
            "--p2",
            "naive",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_invalid_empty_dqn_path_fails():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            "dqn:",
            "--p2",
            "naive",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode != 0
    assert "requires a non-empty model path" in output


@pytest.mark.slow
def test_azul_play_interactive_naive_shortcut():
    # Feed enough "auto" inputs so interactive mode can always choose naive policy.
    user_inputs = "auto\n" * 500
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "text",
            "--p1",
            "interactive",
            "--p2",
            "naive",
        ],
        input=user_inputs,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output


@pytest.mark.slow
def test_azul_play_interactive_displayer_none_fails():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "none",
            "--p1",
            "interactive",
            "--p2",
            "naive",
        ],
        input="4\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode != 0
    assert "Interactive players require a visible displayer" in output


@pytest.mark.slow
def test_azul_play_interactive_quit_aborts_cleanly():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "play",
            "--displayer",
            "text",
            "--p1",
            "interactive",
            "--p2",
            "naive",
        ],
        input="quit\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    assert "Game aborted by user (quit)." in output


@pytest.mark.slow
def test_azul_visualize(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    source_json = Path("tests/assets/DQN_128x128x128_nrounds=5_20260301-160827.json")
    target_json = models_dir / source_json.name
    shutil.copy2(source_json, target_json)
    output_png = tmp_path / "viz.png"

    env = os.environ.copy()
    env["AZUL_MODELS_DIR"] = str(models_dir)
    env["MPLBACKEND"] = "Agg"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "azul.cli",
            "visualize",
            "--save",
            "--output-png",
            str(output_png),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, output
    assert output_png.exists()
    assert output_png.stat().st_size > 0
