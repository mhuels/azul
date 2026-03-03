# Written by Michelle Blom, 2019
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
import sys
import time

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None

from azul.engine.advance_model import AdvancePlayer
from azul.engine.utils import BoardToString, MoveType, PlayerToString, Tile, TileToShortString
from azul.players.naive_player import NaivePlayer
from azul.ui import displayer as ui_displayer


class InteractiveGameAborted(Exception):
    pass


class InteractivePlayer(AdvancePlayer):

    def __init__(self,
                 _id,
                 show_state_text: bool = True,
                 ui_pump=None,
                 set_source_highlight=None,
                 clear_source_highlight=None):
        super().__init__(_id)
        self.show_state_text = show_state_text
        self.ui_pump = ui_pump
        self._queued_source_color: str | None = None
        self._set_source_highlight = set_source_highlight
        self._clear_source_highlight = clear_source_highlight

    def _raise_if_abort_command(self, value: str) -> None:
        if value.strip().lower() in ("quit", "q", "exit"):
            raise InteractiveGameAborted("Game aborted by user (quit).")

    def _map_click_to_source_color(self, clicked: str) -> str | None:
        color_to_short = {
            "blue": "B",
            "yellow": "Y",
            "red": "R",
            "black": "K",
            "white": "W",
        }
        if clicked.startswith("factory_"):
            parts = clicked.split("_")
            # Expect factory_<idx>_<color>
            if len(parts) == 3 and parts[1].isdigit() and parts[2] in color_to_short:
                return f"{int(parts[1])}{color_to_short[parts[2]]}"
            return None
        if clicked.startswith("center_"):
            parts = clicked.split("_")
            if len(parts) == 2 and parts[1] in color_to_short:
                return f"0{color_to_short[parts[1]]}"
            return None
        return None

    def _consume_gui_click(self, step: str | None) -> str | None:
        clicked = ui_displayer.last_clicked_button
        if clicked is None:
            return None
        # Clear once observed so stale clicks do not leak into later prompts.
        ui_displayer.last_clicked_button = None
        if clicked == "quit_button":
            return "quit"

        source_color = self._map_click_to_source_color(clicked)
        if step == "source":
            return source_color

        if step == "destination":
            # Clicking a new source+color during destination selection
            # restarts selection with that new source.
            if source_color is not None:
                self._queued_source_color = source_color
                return "__source_changed__"
            prefix = f"player_{self.id}_"
            if not clicked.startswith(prefix):
                return None
            if clicked.endswith("_floor_line"):
                return "0"
            marker = "_pattern_line_"
            if marker in clicked:
                tail = clicked.split(marker)[-1]
                if tail.isdigit():
                    return tail
            return None

        return None

    def _read_input(self, step: str | None = None) -> str:
        gui_value = self._consume_gui_click(step)
        if gui_value is not None:
            print(gui_value, flush=True)
            self._raise_if_abort_command(gui_value)
            return gui_value
        if msvcrt is not None and sys.stdin.isatty():
            return self._read_input_windows_nonblocking(step=step)
        value = input()
        self._raise_if_abort_command(value)
        return value

    def _read_input_windows_nonblocking(self, step: str | None = None) -> str:
        chars: list[str] = []
        while True:
            gui_value = self._consume_gui_click(step)
            if gui_value is not None:
                print(gui_value, flush=True)
                self._raise_if_abort_command(gui_value)
                return gui_value
            if callable(self.ui_pump):
                self.ui_pump()
            if not msvcrt.kbhit():
                time.sleep(0.02)
                continue
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                # Consume extended key payload.
                if msvcrt.kbhit():
                    msvcrt.getwch()
                continue
            if key in ("\r", "\n"):
                print()
                value = "".join(chars)
                self._raise_if_abort_command(value)
                return value
            if key == "\x08":
                if chars:
                    chars.pop()
                    print("\b \b", end="", flush=True)
                continue
            chars.append(key)
            print(key, end="", flush=True)

    def _format_available_source_colors(self, moves) -> str:
        options = sorted({
            f"{0 if move[0] == MoveType.TAKE_FROM_CENTRE else move[1] + 1}{TileToShortString(move[2].tile_type)}"
            for move in moves
        })
        return " ".join(options)

    def _parse_source_color(self, token: str, num_factories: int) -> tuple[MoveType, int, Tile] | None:
        value = token.strip().upper()
        if len(value) < 2:
            return None
        source_part = value[:-1]
        color_part = value[-1]
        tile_by_short = {
            "B": Tile.BLUE,
            "Y": Tile.YELLOW,
            "R": Tile.RED,
            "K": Tile.BLACK,
            "W": Tile.WHITE,
        }
        tile_type = tile_by_short.get(color_part)
        if tile_type is None:
            return None
        if not source_part.isdigit():
            return None
        source_id = int(source_part)
        if source_id < 0 or source_id > num_factories:
            return None
        if source_id == 0:
            return (MoveType.TAKE_FROM_CENTRE, -1, tile_type)
        return (MoveType.TAKE_FROM_FACTORY, source_id - 1, tile_type)

    def _destination_for_move(self, move) -> int:
        tg = move[2]
        if tg.num_to_pattern_line > 0:
            return tg.pattern_line_dest + 1
        return 0

    def _format_compact_move(self, move) -> str:
        source = 0 if move[0] == MoveType.TAKE_FROM_CENTRE else move[1] + 1
        color = TileToShortString(move[2].tile_type)
        dest = self._destination_for_move(move)
        return f"{source}{color} -> {dest}"

    def SelectMove(self, moves, game_state):
        if callable(self._clear_source_highlight):
            self._clear_source_highlight()
        if self.show_state_text:
            print("AZUL > Player {} is now in control\n".format(self.id))
            print("------------")
            print("Game State")
            print("------------")
            print(BoardToString(game_state))
            print("------------")
            print("Player State")
            print("------------")
            print(PlayerToString(self.id, game_state.players[self.id]))

        next_source_color: str | None = None
        while True:
            if next_source_color is None:
                print("> Select source+color (source: 0=center, 1-5=factory; color: B/Y/R/K/W):")
                print(f"> Available: {self._format_available_source_colors(moves)}")
                print("(auto) Pick move via naive policy")
                print("(quit) Quit game")
                option = self._read_input(step="source").strip()
            else:
                option = next_source_color
                next_source_color = None
                print(f"> Selected source+color: {option}")
            option_upper = option.upper()
            if option.lower() == "auto":
                auto_move = NaivePlayer(self.id).SelectMove(moves, game_state)
                if callable(self._clear_source_highlight):
                    self._clear_source_highlight()
                print(f"> Auto selected: {self._format_compact_move(auto_move)}")
                return auto_move

            source_color = self._parse_source_color(option_upper, len(game_state.factories))
            if source_color is None:
                if callable(self._clear_source_highlight):
                    self._clear_source_highlight()
                print("> Invalid source+color input.")
                continue

            move_type, factory_id, tile_type = source_color
            matching_moves = [
                move for move in moves
                if move[0] == move_type and move[1] == factory_id and move[2].tile_type == tile_type
            ]
            if not matching_moves:
                if callable(self._clear_source_highlight):
                    self._clear_source_highlight()
                print("> No legal move for that source+color.")
                continue
            if callable(self._set_source_highlight):
                self._set_source_highlight(option_upper)

            while True:
                valid_dests = sorted({self._destination_for_move(move) for move in matching_moves})
                print(f"> Choose destination line (0=floor, 1-5=pattern line). Available: {valid_dests}")
                print("(back) Return to source+color prompt")
                dest_raw = self._read_input(step="destination").strip()
                if dest_raw == "__source_changed__":
                    next_source_color = self._queued_source_color
                    self._queued_source_color = None
                    if callable(self._set_source_highlight) and next_source_color is not None:
                        self._set_source_highlight(next_source_color.upper())
                    break
                if dest_raw.lower() == "back":
                    if callable(self._clear_source_highlight):
                        self._clear_source_highlight()
                    break
                if not dest_raw.isdigit():
                    print("> Invalid destination. Enter 0-5.")
                    continue
                dest = int(dest_raw)
                if dest < 0 or dest > 5:
                    print("> Invalid destination. Enter 0-5.")
                    continue
                for move in matching_moves:
                    if self._destination_for_move(move) == dest:
                        if callable(self._clear_source_highlight):
                            self._clear_source_highlight()
                        return move
                print("> That destination is not legal for the selected source+color.")
