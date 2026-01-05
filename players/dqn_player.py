from pathlib import Path

import keras

from advance_model import AdvancePlayer
from model import GameState, Move
from players import rl_utils


class DQNPlayer(AdvancePlayer):

    def __init__(self, _id: int):
        super().__init__(_id)
        self.model = rl_utils.initialize_model()

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        s, _ = rl_utils.encode_state(game_state)
        mask = rl_utils.encode_legal_mask(moves)
        action_idx = rl_utils.policy_dqn(model=self.model, s=s, mask=mask)
        best_move = rl_utils.decode_action(action_idx, moves)
        return best_move
