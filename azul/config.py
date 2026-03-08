# SPDX-License-Identifier: GPL-3.0-or-later

import os
from pathlib import Path

AZUL_MODELS_DIR_ENV_VAR = "AZUL_MODELS_DIR"
AZUL_MODELS_DIR_DEFAULT = Path("models")
TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"


def get_models_dir() -> Path:
    value = os.getenv(AZUL_MODELS_DIR_ENV_VAR)
    if value:
        return Path(value)
    return AZUL_MODELS_DIR_DEFAULT
