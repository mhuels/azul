# SPDX-License-Identifier: GPL-3.0-or-later

from typing import Literal

from azul.ui.interaction_tokens import CLICK_CENTER_PREFIX, CLICK_FACTORY_PREFIX

FactoryId = int | Literal["center"]

TILE_INDEX_TO_NAME = {
    0: "blue",
    1: "yellow",
    2: "red",
    3: "black",
    4: "white",
    5: "start",
    6: "penalty",
}

TILE_INDEX_TO_SHORT = {
    0: "B",
    1: "Y",
    2: "R",
    3: "K",
    4: "W",
}

COLOR_NAME_TO_SHORT = {
    "blue": "B",
    "yellow": "Y",
    "red": "R",
    "black": "K",
    "white": "W",
}


def click_id_for_factory_tile(factory_id: FactoryId, tile_index: int | None) -> str:
    if factory_id == "center" or factory_id == 5:
        if tile_index is None:
            return "center"
        color_name = TILE_INDEX_TO_NAME.get(tile_index, "unknown")
        return f"{CLICK_CENTER_PREFIX}{color_name}"
    # Internal factory_id is 0-based; click id should be 1-based for humans.
    display_factory_id = int(factory_id) + 1
    if tile_index is None:
        return f"{CLICK_FACTORY_PREFIX}{display_factory_id}"
    color_name = TILE_INDEX_TO_NAME.get(tile_index, "unknown")
    return f"{CLICK_FACTORY_PREFIX}{display_factory_id}_{color_name}"


def source_token_from_click_id(clicked: str) -> str | None:
    if clicked.startswith(CLICK_FACTORY_PREFIX):
        parts = clicked.split("_")
        # Expected: factory_<1-based-index>_<color>
        if len(parts) == 3 and parts[1].isdigit() and parts[2] in COLOR_NAME_TO_SHORT:
            return f"{int(parts[1])}{COLOR_NAME_TO_SHORT[parts[2]]}"
        return None
    if clicked.startswith(CLICK_CENTER_PREFIX):
        parts = clicked.split("_")
        if len(parts) == 2 and parts[1] in COLOR_NAME_TO_SHORT:
            return f"0{COLOR_NAME_TO_SHORT[parts[1]]}"
        return None
    return None
