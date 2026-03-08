# SPDX-License-Identifier: GPL-3.0-or-later

from enum import StrEnum


class DisplayerMode(StrEnum):
    GUI = "gui"
    TEXT = "text"
    NONE = "none"


class PlayerType(StrEnum):
    INTERACTIVE = "interactive"
    DQN = "dqn"
    NAIVE = "naive"


class RewardTiming(StrEnum):
    IMMEDIATE = "immediate"
    DELAYED = "delayed"
