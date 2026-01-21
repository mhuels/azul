from pathlib import Path

from advance_model import AdvancePlayer
from model import GameState, Move
from players import rl_utils
from players.custom_imports import keras


class ImitationPlayer(AdvancePlayer):

    def __init__(self, _id: int):
        super().__init__(_id)
        self.model = keras.models.load_model(
            Path("models") / "Imitated_NaivePlayer_128x128_epochs=100_20260103-220158.keras")

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        obs, _ = rl_utils.encode_state(game_state)
        mask = rl_utils.encode_legal_mask(moves)
        action_idx, _ = rl_utils.policy(model=self.model, s=obs, mask=mask)
        best_move = rl_utils.decode_action(action_idx, moves)
        return best_move
