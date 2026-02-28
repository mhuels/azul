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
