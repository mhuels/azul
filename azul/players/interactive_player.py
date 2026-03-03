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


class InteractiveGameAborted(Exception):
    pass


class InteractivePlayer(AdvancePlayer):

    def __init__(self, _id, show_state_text: bool = True, ui_pump=None):
        super().__init__(_id)
        self.show_state_text = show_state_text
        self.ui_pump = ui_pump

    def _read_input(self) -> str:
        if msvcrt is not None and sys.stdin.isatty():
            return self._read_input_windows_nonblocking()
        value = input()
        if value.strip().lower() in ("quit", "q", "exit"):
            raise InteractiveGameAborted("Game aborted by user (quit).")
        return value

    def _read_input_windows_nonblocking(self) -> str:
        chars: list[str] = []
        while True:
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
                if value.strip().lower() in ("quit", "q", "exit"):
                    raise InteractiveGameAborted("Game aborted by user (quit).")
                return value
            if key == "\x08":
                if chars:
                    chars.pop()
                    print("\b \b", end="", flush=True)
                continue
            chars.append(key)
            print(key, end="", flush=True)

    def _format_available_source_colors(self, moves) -> str:
        options = sorted(
            {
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

    def SelectMove(self, moves, game_state):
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

        while True:
            print("> Select source+color (e.g. 1B, 0W; 0 means centre):")
            print(f"> Available: {self._format_available_source_colors(moves)}")
            print("(auto) Pick move via naive policy")
            print("(quit) Quit game")
            print("(back) Repeat prompt")

            option = self._read_input().strip()
            option_upper = option.upper()
            if option.lower() == "back":
                continue
            if option.lower() == "auto":
                return NaivePlayer(self.id).SelectMove(moves, game_state)

            source_color = self._parse_source_color(option_upper, len(game_state.factories))
            if source_color is None:
                print("> Invalid source+color input. Example: 1B or 0W.")
                continue

            move_type, factory_id, tile_type = source_color
            matching_moves = [
                move for move in moves
                if move[0] == move_type and move[1] == factory_id and move[2].tile_type == tile_type
            ]
            if not matching_moves:
                print("> No legal move for that source+color.")
                continue

            while True:
                valid_dests = sorted({self._destination_for_move(move) for move in matching_moves})
                print(f"> Choose destination line (0=floor, 1-5=pattern line). Available: {valid_dests}")
                print("(back) Return to source+color prompt")
                dest_raw = self._read_input().strip()
                if dest_raw.lower() == "back":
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
                        return move
                print("> That destination is not legal for the selected source+color.")
