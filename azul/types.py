from enum import StrEnum


class DisplayerMode(StrEnum):
    GUI = "gui"
    TEXT = "text"
    NONE = "none"


class PlayerType(StrEnum):
    INTERACTIVE = "interactive"
    DQN = "dqn"
    NAIVE = "naive"
