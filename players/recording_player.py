import pickle

import h5py
import numpy as np

from advance_model import AdvancePlayer
from model import GameState, Move
from players import rl_utils


class Sink:

    def __init__(self):
        self.game_uuid_list: list[np.ndarray] = []
        self.X_list: list[np.ndarray] = []
        self.X_labels: np.ndarray | None = None
        self.y_list: list[np.ndarray] = []
        self.R_list: list[float] = []

    def add(self, game_uuid: str, X: np.ndarray, y: tuple[int, int, int], R: float | None = None):
        self.game_uuid_list.append(game_uuid)
        self.X_list.append(X)
        self.y_list.append(y)
        if R is not None:
            self.R_list.append(R)

    def to_hdf5(self, file_path: str):
        with h5py.File(file_path, "w") as f:
            f.create_dataset("game_uuid", data=np.array(self.game_uuid_list, dtype="S"))
            X_ds = f.create_dataset("X", data=np.stack(self.X_list))
            if self.X_labels is not None:
                X_ds.attrs["labels"] = self.X_labels.astype("S")
            f.create_dataset("y", data=np.array(self.y_list, dtype=np.int32))
            if self.R_list:
                f.create_dataset("R", data=np.array(self.R_list, dtype=np.float32))


class RecordingPlayer:

    def __init__(self, base_player: AdvancePlayer, enabled: bool = True):
        self._base = base_player
        self.sink = Sink()
        self.enabled = enabled

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        move = self._base.SelectMove(moves, game_state)
        if self.enabled:
            X, X_labels = rl_utils.encode_state(game_state)  # s in DQN-framework
            y = rl_utils.encode_action(move)  # a in DQN-framework
            R = rl_utils.reward_for_move(game_state=game_state, move=move)
            # TODO: add s' for DQN-framework
            self.sink.add(X=X, y=y, R=R, game_uuid=game_state.game_uuid)
            if X_labels is not None and self.sink.X_labels is None:
                self.sink.X_labels = X_labels
        return move

    def __getattr__(self, name):
        # Called only if attribute is not found on RecordingPlayer
        return getattr(self._base, name)
