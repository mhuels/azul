# SPDX-License-Identifier: GPL-3.0-or-later

from azul.engine.advance_model import AdvancePlayer
from azul.engine.model import GameState, Move
from azul.train import rl_utils
from azul.train.custom_imports import keras


class DQNPlayer(AdvancePlayer):

    def __init__(self, _id: int, model: keras.Model | None = None, epsilon: float = 0.):
        super().__init__(_id)
        if model is None:
            self.model = rl_utils.initialize_model()
        else:
            self.model = model
        self.epsilon = epsilon
        self.last_q_chosen: float = float('nan')  # Store the Q-value of the last chosen action

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        s, _ = rl_utils.encode_state(game_state, player_id=self.id)
        mask = rl_utils.encode_legal_mask(moves)
        action_idx, self.last_q_chosen = rl_utils.policy(model=self.model, s=s, mask=mask, epsilon=self.epsilon)
        best_move = rl_utils.decode_action(action_idx, moves)
        return best_move
