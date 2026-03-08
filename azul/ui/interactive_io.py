# SPDX-License-Identifier: GPL-3.0-or-later

from dataclasses import dataclass
from typing import Callable


def _noop() -> None:
    return None


def _noop_poll() -> str | None:
    return None


def _noop_set_source_highlight(_token: str) -> None:
    return None


@dataclass(slots=True)
class InteractiveIO:
    """Narrow bridge for InteractivePlayer <-> displayer communication.

    This object carries only the UI hooks an interactive player needs:
    pumping the UI loop, polling click events, and updating source
    highlighting. It avoids passing the full displayer object into the player.
    """

    ui_pump: Callable[[], None] = _noop
    click_event_poll: Callable[[], str | None] = _noop_poll
    set_source_highlight: Callable[[str], None] = _noop_set_source_highlight
    clear_source_highlight: Callable[[], None] = _noop
