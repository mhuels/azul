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
from azul.ui.click_tokens import source_token_from_click_id
from azul.ui.interactive_io import InteractiveIO
from azul.ui.interaction_tokens import (
    CLICK_FLOOR_LINE_SUFFIX,
    CLICK_PATTERN_LINE_MARKER,
    CLICK_QUIT_BUTTON,
    INPUT_COMMAND_AUTO,
    INPUT_COMMAND_BACK,
    INPUT_COMMAND_QUIT,
    SOURCE_CHANGED_SENTINEL,
    STEP_DESTINATION,
    STEP_SOURCE,
    player_click_prefix,
)
from azul.ui.move_selection import parse_destination_token, parse_source_token


class InteractiveGameAborted(Exception):
    pass


class InteractivePlayer(AdvancePlayer):

    def __init__(self,
                 _id,
                 show_state_text: bool = True,
                 interactive_io: InteractiveIO | None = None):
        super().__init__(_id)
        self.show_state_text = show_state_text
        self._interactive_io = interactive_io or InteractiveIO()
        self._queued_source_color: str | None = None

    def _raise_if_abort_command(self, value: str) -> None:
        if value.strip().lower() in (INPUT_COMMAND_QUIT, "q", "exit"):
            raise InteractiveGameAborted("Game aborted by user (quit).")

    def _map_click_to_source_color(self, clicked: str) -> str | None:
        return source_token_from_click_id(clicked)

    def _consume_gui_click(self, step: str | None) -> str | None:
        if not callable(self._interactive_io.click_event_poll):
            return None
        clicked = self._interactive_io.click_event_poll()
        if clicked is None:
            return None
        if clicked == CLICK_QUIT_BUTTON:
            return INPUT_COMMAND_QUIT

        source_color = self._map_click_to_source_color(clicked)
        if step == STEP_SOURCE:
            return source_color

        if step == STEP_DESTINATION:
            # Clicking a new source+color during destination selection
            # restarts selection with that new source.
            if source_color is not None:
                self._queued_source_color = source_color
                return SOURCE_CHANGED_SENTINEL
            prefix = player_click_prefix(self.id)
            if not clicked.startswith(prefix):
                return None
            if clicked.endswith(CLICK_FLOOR_LINE_SUFFIX):
                return "0"
            marker = CLICK_PATTERN_LINE_MARKER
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
            if callable(self._interactive_io.ui_pump):
                self._interactive_io.ui_pump()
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
        parsed = parse_source_token(token, num_factories)
        if parsed is None:
            return None
        source_id, color_part = parsed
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
        if callable(self._interactive_io.clear_source_highlight):
            self._interactive_io.clear_source_highlight()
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
                option = self._read_input(step=STEP_SOURCE).strip()
            else:
                option = next_source_color
                next_source_color = None
                print(f"> Selected source+color: {option}")
            option_upper = option.upper()
            if option.lower() == INPUT_COMMAND_AUTO:
                auto_move = NaivePlayer(self.id).SelectMove(moves, game_state)
                if callable(self._interactive_io.clear_source_highlight):
                    self._interactive_io.clear_source_highlight()
                print(f"> Auto selected: {self._format_compact_move(auto_move)}")
                return auto_move

            source_color = self._parse_source_color(option_upper, len(game_state.factories))
            if source_color is None:
                print("> Invalid source+color input.")
                continue

            move_type, factory_id, tile_type = source_color
            matching_moves = [
                move for move in moves
                if move[0] == move_type and move[1] == factory_id and move[2].tile_type == tile_type
            ]
            if not matching_moves:
                print("> No legal move for that source+color.")
                continue
            if callable(self._interactive_io.set_source_highlight):
                self._interactive_io.set_source_highlight(option_upper)

            while True:
                valid_dests = sorted({self._destination_for_move(move) for move in matching_moves})
                print(f"> Choose destination line (0=floor, 1-5=pattern line). Available: {valid_dests}")
                print("(back) Return to source+color prompt")
                dest_raw = self._read_input(step=STEP_DESTINATION).strip()
                if dest_raw == SOURCE_CHANGED_SENTINEL:
                    candidate_source = self._queued_source_color
                    self._queued_source_color = None
                    if candidate_source is None:
                        continue
                    parsed_candidate = self._parse_source_color(candidate_source.upper(), len(game_state.factories))
                    if parsed_candidate is None:
                        continue
                    cand_move_type, cand_factory_id, cand_tile_type = parsed_candidate
                    candidate_moves = [
                        move for move in moves if move[0] == cand_move_type and move[1] == cand_factory_id
                        and move[2].tile_type == cand_tile_type
                    ]
                    if not candidate_moves:
                        print("> No legal move for that source+color.")
                        continue
                    next_source_color = candidate_source
                    break
                if dest_raw.lower() == INPUT_COMMAND_BACK:
                    if callable(self._interactive_io.clear_source_highlight):
                        self._interactive_io.clear_source_highlight()
                    break
                dest = parse_destination_token(dest_raw, min_dest=0, max_dest=5)
                if dest is None:
                    print("> Invalid destination. Enter 0-5.")
                    continue
                for move in matching_moves:
                    if self._destination_for_move(move) == dest:
                        if callable(self._interactive_io.clear_source_highlight):
                            self._interactive_io.clear_source_highlight()
                        return move
                print("> That destination is not legal for the selected source+color.")
