import os
import subprocess
import sys
from pathlib import Path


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
