import h5py
import numpy as np
import tensorflow as tf

from advance_model import AdvancePlayer
from model import GameState, Move
from players import rl_utils


class Sink:

    def __init__(self):
        self.game_uuid_list: list[np.ndarray] = []
        self.s_labels: np.ndarray | None = None
        self.s_list: list[np.ndarray] = []
        self.a_list: list[int] = []
        self.a_mask_list: list[np.ndarray] = []
        self.R_list: list[float] = []
        self.s2_list: list[np.ndarray] = []
        self.a2_mask_list: list[np.ndarray] = []
        self.done_list: list[bool] = []

    def add(
        self,
        game_uuid: str,
        s: np.ndarray,
        a: int,
        a_mask: np.ndarray,
        R: float,
        s2: np.ndarray,
        done: bool,
        a2_mask: np.ndarray,
    ):
        self.game_uuid_list.append(game_uuid)
        self.s_list.append(s)
        self.a_list.append(a)
        self.a_mask_list.append(a_mask)
        self.R_list.append(R)
        self.s2_list.append(s2)
        self.done_list.append(done)
        self.a2_mask_list.append(a2_mask)

    def to_hdf5(self, file_path: str):
        with h5py.File(file_path, "w") as f:
            f.create_dataset("game_uuid", data=np.array(self.game_uuid_list, dtype="S"))
            s_dataset = f.create_dataset("s", data=np.stack(self.s_list))
            f.create_dataset("a", data=np.array(self.a_list, dtype=np.int32))
            f.create_dataset("a_mask", data=np.stack(self.a_mask_list))
            f.create_dataset("R", data=np.array(self.R_list, dtype=np.float32))
            s2_dataset = f.create_dataset("s2", data=np.stack(self.s2_list))
            f.create_dataset("done", data=np.array(self.done_list, dtype=bool))
            f.create_dataset("a2_mask", data=np.stack(self.a2_mask_list))
            if self.s_labels is not None:
                s_dataset.attrs["labels"] = self.s_labels.astype("S")
                s2_dataset.attrs["labels"] = self.s_labels.astype("S")

    def to_tensors(self) -> dict[str, tf.Tensor]:
        return {
            "game_uuid": tf.convert_to_tensor(self.game_uuid_list),
            "s": tf.convert_to_tensor(self.s_list),
            "a": tf.convert_to_tensor(self.a_list),
            "a_mask": tf.convert_to_tensor(self.a_mask_list),
            "R": tf.convert_to_tensor(self.R_list),
            "s2": tf.convert_to_tensor(self.s2_list),
            "done": tf.convert_to_tensor(self.done_list),
            "a2_mask": tf.convert_to_tensor(self.a2_mask_list),
        }


class RecordingPlayer:

    def __init__(self, base_player: AdvancePlayer, enabled: bool = True):
        self._base = base_player
        self.sink = Sink()
        self.enabled = enabled

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        move = self._base.SelectMove(moves, game_state)
        if self.enabled:
            s, s_labels = rl_utils.encode_state(game_state)
            a = rl_utils.encode_action(move)
            a_mask = rl_utils.encode_legal_mask(moves)
            R = rl_utils.reward_for_move(game_state=game_state, move=move)
            s2 = np.zeros_like(s)  # added later from outside after the move is applied
            a2_mask = np.zeros_like(a_mask)  # added later from outside after the move is applied
            done = False  # added later from outside after the game ends
            self.sink.add(
                game_uuid=game_state.game_uuid,
                s=s,
                a=a,
                a_mask=a_mask,
                R=R,
                s2=s2,
                a2_mask=a2_mask,
                done=done,
            )
            if s_labels is not None and self.sink.s_labels is None:
                self.sink.s_labels = s_labels
        return move

    def __getattr__(self, name):
        # Called only if attribute is not found on RecordingPlayer
        return getattr(self._base, name)
