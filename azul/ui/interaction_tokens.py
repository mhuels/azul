# SPDX-License-Identifier: GPL-3.0-or-later

STEP_SOURCE = "source"
STEP_DESTINATION = "destination"

CLICK_QUIT_BUTTON = "quit_button"
CLICK_FACTORY_PREFIX = "factory_"
CLICK_CENTER_PREFIX = "center_"
CLICK_PLAYER_PREFIX_TEMPLATE = "player_{player_id}_"
CLICK_PATTERN_LINE_MARKER = "_pattern_line_"
CLICK_FLOOR_LINE_SUFFIX = "_floor_line"

INPUT_COMMAND_QUIT = "quit"
INPUT_COMMAND_AUTO = "auto"
INPUT_COMMAND_BACK = "back"
SOURCE_CHANGED_SENTINEL = "__source_changed__"


def player_click_prefix(player_id: int) -> str:
    return CLICK_PLAYER_PREFIX_TEMPLATE.format(player_id=player_id)


def pattern_line_click_id(player_id: int, line_id: int) -> str:
    return f"{player_click_prefix(player_id)}pattern_line_{line_id}"


def floor_line_click_id(player_id: int) -> str:
    return f"{player_click_prefix(player_id)}floor_line"
