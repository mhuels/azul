# SPDX-License-Identifier: GPL-3.0-or-later

import os
from pathlib import Path

AZUL_MODELS_DIR_ENV_VAR = "AZUL_MODELS_DIR"
AZUL_PACKAGE_DIR = Path(__file__).resolve().parent
AZUL_PROJECT_ROOT = AZUL_PACKAGE_DIR.parent
AZUL_MODELS_DIR_DEFAULT = AZUL_PROJECT_ROOT / "models"
AZUL_REGISTERED_MODELS_DIR = AZUL_PROJECT_ROOT / "models_registered"
AZUL_RESOURCES_DIR = AZUL_PROJECT_ROOT / "resources"
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"


def get_models_dir() -> Path:
    value = os.getenv(AZUL_MODELS_DIR_ENV_VAR)
    if value:
        return Path(value)
    return AZUL_MODELS_DIR_DEFAULT
