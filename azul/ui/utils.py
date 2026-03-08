# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from upstream Azul projects in chronological order:
# 1) Michelle Blom's AZUL repository.
# 2) Guang Hu and Ruihan Zhang's AZUL fork.
# Primary upstream path in Guang Hu/Zhang fork: display_utils.py.
# Additional upstream source in Michelle Blom's repository: utils.py
# (`B2S`, `PlayerToString`, `TileDisplayToString`, `BoardToString`).
# Modified in this repository by Marcel Hülsberg, 2026.
# Summary of local modifications:
# - Ported imports to package-local modules (`azul.engine.utils`).
# - Moved text-rendering helpers out of engine utils into this UI module.
# - Kept board geometry/data structures while modernizing Python style.
"""UI helper utilities for board and player rendering."""

from azul.engine.utils import Tile, TileToShortString


class BoardTile:

    def __init__(self, x, y, index):
        self.empty = True
        self.x = x
        self.y = y
        self.content = 7
        self.index = index


class BoardRow:

    def __init__(self, index):
        self.tiles = []
        if index == 0:
            self.tiles.append(BoardTile(154, 3, 0))
        elif index == 1:
            self.tiles.append(BoardTile(154, 40, 0))
            self.tiles.append(BoardTile(116, 40, 1))
        elif index == 2:
            self.tiles.append(BoardTile(154, 78, 0))
            self.tiles.append(BoardTile(116, 78, 1))
            self.tiles.append(BoardTile(78, 78, 2))
        elif index == 3:
            self.tiles.append(BoardTile(154, 116, 0))
            self.tiles.append(BoardTile(116, 116, 1))
            self.tiles.append(BoardTile(78, 116, 2))
            self.tiles.append(BoardTile(40, 116, 3))
        elif index == 4:
            self.tiles.append(BoardTile(154, 155, 0))
            self.tiles.append(BoardTile(116, 155, 1))
            self.tiles.append(BoardTile(78, 155, 2))
            self.tiles.append(BoardTile(40, 155, 3))
            self.tiles.append(BoardTile(2, 155, 4))
        elif index == 5:
            self.tiles.append(BoardTile(3, 220, 0))
            self.tiles.append(BoardTile(44, 220, 0))
            self.tiles.append(BoardTile(85, 220, 0))
            self.tiles.append(BoardTile(126, 220, 0))
            self.tiles.append(BoardTile(167, 220, 0))
            self.tiles.append(BoardTile(208, 220, 0))
            self.tiles.append(BoardTile(249, 220, 0))
        else:
            for x in range(5):
                self.tiles.append(BoardTile(211 + 38 * x, 38 * (index - 6) + 3, x))


class PlayerBoard:

    def __init__(self, player_id, canvas, label):
        # Player ID
        self.player_id = player_id
        self.player_name = ""
        self.display_board = canvas
        self.playing_board = []
        self.scoring_board = []
        self.naming = label

        for x in range(6):
            self.playing_board.append(BoardRow(x))

        for x in range(6, 11):
            self.scoring_board.append(BoardRow(x))


class BoardFactory:

    def __init__(self, factory_id):
        self.id = factory_id
        self.factory_displayer = None
        self.tile_displayer = []
        self.tile_num = []
        self.tile_num_displayer = []


def B2S(binary):
    if binary == 0:
        return "_"
    else:
        return "x"


def PlayerToString(player_id, ps):
    desc = "Player {} score {}\n".format(player_id, ps.score)

    # Add pattern lines states to description
    for i in range(ps.GRID_SIZE):
        filled = ""
        if ps.lines_tile[i] != -1:
            tt = ps.lines_tile[i]
            ts = TileToShortString(tt)
            num = ps.lines_number[i]
            filled = ""
            for j in range(num):
                filled += "{} ".format(ts)
            for j in range(num, i + 1):
                filled += "_ "

            for j in range(i + 1, 5):
                filled += "  "

        else:
            assert ps.lines_number[i] == 0
            for j in range(i + 1):
                filled += "_ "
            for j in range(i + 1, 5):
                filled += "  "

        # Add corresponding grid line
        if i == 0:
            filled += " {}/B {}/Y {}/R {}/K {}/W\n".format(B2S(ps.grid_state[0][0]), B2S(ps.grid_state[0][1]),
                                                           B2S(ps.grid_state[0][2]), B2S(ps.grid_state[0][3]),
                                                           B2S(ps.grid_state[0][4]))
        elif i == 1:
            filled += " {}/W {}/B {}/Y {}/R {}/K\n".format(B2S(ps.grid_state[1][0]), B2S(ps.grid_state[1][1]),
                                                           B2S(ps.grid_state[1][2]), B2S(ps.grid_state[1][3]),
                                                           B2S(ps.grid_state[1][4]))
        elif i == 2:
            filled += " {}/K {}/W {}/B {}/Y {}/R\n".format(B2S(ps.grid_state[2][0]), B2S(ps.grid_state[2][1]),
                                                           B2S(ps.grid_state[2][2]), B2S(ps.grid_state[2][3]),
                                                           B2S(ps.grid_state[2][4]))
        elif i == 3:
            filled += " {}/R {}/K {}/W {}/B {}/Y\n".format(B2S(ps.grid_state[3][0]), B2S(ps.grid_state[3][1]),
                                                           B2S(ps.grid_state[3][2]), B2S(ps.grid_state[3][3]),
                                                           B2S(ps.grid_state[3][4]))
        elif i == 4:
            filled += " {}/Y {}/R {}/K {}/W {}/B\n".format(B2S(ps.grid_state[4][0]), B2S(ps.grid_state[4][1]),
                                                           B2S(ps.grid_state[4][2]), B2S(ps.grid_state[4][3]),
                                                           B2S(ps.grid_state[4][4]))

        desc += "    Line {} {}\n".format(i + 1, filled)

    # Add floor state to description
    floor = "Floor line "
    for i in ps.floor:
        if i == 1:
            floor += "x "
        else:
            floor += "_ "
    desc += floor
    desc += "\n"

    return desc


def TileDisplayToString(td):
    if td.total == 0:
        return "No Tiles"

    res = ""
    for tile in Tile:
        if td.tiles[tile] > 0:
            res += "{}x{} ".format(td.tiles[tile], TileToShortString(tile))

    return res


def BoardToString(game_state):
    # return description of centre pool and factory tiles
    desc = ""
    i = 1
    for fd in game_state.factories:
        contents = TileDisplayToString(fd)
        desc += "Factory {} has {}\n".format(i, contents)
        i += 1

    desc += "Centre has {}".format(TileDisplayToString(game_state.centre_pool))

    if game_state.first_player_taken:
        desc += "\n"
    else:
        desc += " + first player token (-1)\n"

    return desc
