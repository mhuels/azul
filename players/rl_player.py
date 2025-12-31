from advance_model import AdvancePlayer
from model import GameState, Move


class myPlayer(AdvancePlayer):

    def __init__(self, _id):
        super().__init__(_id)

    def SelectMove(self, moves: list[Move], game_state: GameState):
        # Select move that involves placing the most number of tiles
        # in a pattern line. Tie break on number placed in floor line.
        most_to_line = -1
        corr_to_floor = 0

        best_move = None

        for mid, fid, tgrab in moves:
            if most_to_line == -1:
                best_move = (mid, fid, tgrab)
                most_to_line = tgrab.num_to_pattern_line
                corr_to_floor = tgrab.num_to_floor_line
                continue

            if tgrab.num_to_pattern_line > most_to_line:
                best_move = (mid, fid, tgrab)
                most_to_line = tgrab.num_to_pattern_line
                corr_to_floor = tgrab.num_to_floor_line
            elif tgrab.num_to_pattern_line == most_to_line and tgrab.num_to_pattern_line < corr_to_floor:
                best_move = (mid, fid, tgrab)
                most_to_line = tgrab.num_to_pattern_line
                corr_to_floor = tgrab.num_to_floor_line

        return best_move
