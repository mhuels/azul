from pathlib import Path

from advance_model import AdvancePlayer
from model import GameState, Move
from players import rl_utils
from players.custom_imports import keras


class DQNPlayer(AdvancePlayer):

    def __init__(self, _id: int, model: keras.Model | None = None):
        super().__init__(_id)
        if model is None:
            self.model = rl_utils.initialize_model()
        else:
            self.model = model

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        s, _ = rl_utils.encode_state(game_state)
        mask = rl_utils.encode_legal_mask(moves)
        action_idx = rl_utils.policy(model=self.model, s=s, mask=mask)
        best_move = rl_utils.decode_action(action_idx, moves)
        return best_move
