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
# SPDX-License-Identifier: GPL-3.0-or-later
# Modified in this repository by Marcel Hülsberg, 2026.
# Summary of local modifications:
# - Renamed `Move` enum to `MoveType` and updated move-string rendering accordingly.
# - Removed board/player text-rendering helpers from engine utils (now in UI layer).
# - Applied cleanup/typing-oriented refactors while keeping core move/tile helpers.

from enum import IntEnum


# There are 5 types of tiles in the game, each differentiated by colour.
class Tile(IntEnum):
    BLUE = 0
    YELLOW = 1
    RED = 2
    BLACK = 3
    WHITE = 4


# There are 2 types of moves a player can perform in the game
class MoveType(IntEnum):
    TAKE_FROM_FACTORY = 1
    TAKE_FROM_CENTRE = 2


# Bundle together a player's activity in the game for use in
# updating a policy
class PlayerTrace:

    def __init__(self, pid):
        # Player ID
        self.id = pid

        # Round by round move history
        self.moves = []

        # Round by round scores
        self.round_scores = []

        # Bonus scores
        self.bonuses = 0

    def StartRound(self):
        self.moves.append(list())
        self.round_scores.append(0)


# Structure recording the number, type, and destination of tiles
# collected by a player. Note that the sum of 'num_to_pattern_line'
# and 'num_to_floor_line' must equal 'number'.
class TileGrab:

    def __init__(self):
        self.tile_type = -1
        self.number = 0
        self.pattern_line_dest = -1
        self.num_to_pattern_line = 0
        self.num_to_floor_line = 0


def SameTG(tg1, tg2):
    if tg1.tile_type != tg2.tile_type:
        return False

    if tg1.number != tg2.number:
        return False

    if tg1.pattern_line_dest != tg2.pattern_line_dest:
        return False

    if tg1.num_to_pattern_line != tg2.num_to_pattern_line:
        return False

    if tg1.num_to_floor_line != tg2.num_to_floor_line:
        return False

    return True


def ValidMove(c, moves):
    for m in moves:
        if c[0] == m[0] and c[1] == m[1] and SameTG(c[2], m[2]):
            return True
    return False


def TileToString(tile):
    if tile == Tile.RED:
        return "red (R)"
    elif tile == Tile.BLUE:
        return "blue (B)"
    elif tile == Tile.WHITE:
        return "white (W)"
    elif tile == Tile.BLACK:
        return "black (K)"
    elif tile == Tile.YELLOW:
        return "yellow (Y)"
    else:
        return "unknown (U)"


def TileToShortString(tile):
    if tile == Tile.RED:
        return "R"
    elif tile == Tile.BLUE:
        return "B"
    elif tile == Tile.WHITE:
        return "W"
    elif tile == Tile.BLACK:
        return "K"
    elif tile == Tile.YELLOW:
        return "Y"
    else:
        return "U"


def MoveToString(player_id, move):
    tg = move[2]

    if move[0] == MoveType.TAKE_FROM_FACTORY:
        desc1 = "Player {} takes {} {} tiles from factory {}".format(player_id, tg.number, TileToString(tg.tile_type),
                                                                     move[1] + 1)

        if tg.num_to_pattern_line > 0:
            desc1 += "\n   {} {} placed in pattern line {}".format(tg.num_to_pattern_line,
                                                                   TileToShortString(tg.tile_type),
                                                                   tg.pattern_line_dest + 1)

        if tg.num_to_floor_line > 0:
            desc1 += "\n   {} {} placed in floor line".format(tg.num_to_floor_line, TileToShortString(tg.tile_type))
        return desc1

    elif move[0] == MoveType.TAKE_FROM_CENTRE:
        desc1 = "Player {} takes {} {} tiles from centre".format(player_id, tg.number, TileToString(tg.tile_type))

        if tg.num_to_pattern_line > 0:
            desc1 += "\n   {} {} placed in pattern line {}".format(tg.num_to_pattern_line,
                                                                   TileToShortString(tg.tile_type),
                                                                   tg.pattern_line_dest + 1)

        if tg.num_to_floor_line > 0:
            desc1 += "\n   {} {} placed in floor line".format(tg.num_to_floor_line, TileToShortString(tg.tile_type))
        return desc1

    return "Unknown Move"


