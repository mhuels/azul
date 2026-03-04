from dataclasses import dataclass
from typing import Callable


@dataclass(slots=True)
class InteractiveIO:
    """Narrow bridge for InteractivePlayer <-> displayer communication.

    This object carries only the UI hooks an interactive player needs:
    pumping the UI loop, polling click events, and updating source
    highlighting. It avoids passing the full displayer object into the player.
    """

    ui_pump: Callable[[], None] | None = None
    click_event_poll: Callable[[], str | None] | None = None
    set_source_highlight: Callable[[str], None] | None = None
    clear_source_highlight: Callable[[], None] | None = None
