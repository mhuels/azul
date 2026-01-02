import rl_utils

from advance_model import AdvancePlayer
from model import GameState, Move


class myPlayer(AdvancePlayer):

    def __init__(self, _id: int, record_decision_data: bool = False):
        super().__init__(_id)
        self.record_decision_data = record_decision_data

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        obs = rl_utils.encode_state(game_state)
        mask = rl_utils.encode_legal_mask(moves)
        action_idx = rl_utils.policy(obs, mask)
        best_move = rl_utils.decode_action(action_idx, moves)
        return best_move
