# SPDX-License-Identifier: GPL-3.0-or-later

import h5py
import numpy as np
from azul.train.custom_imports import tf

from azul.engine.advance_model import AdvancePlayer
from azul.engine.model import GameState, Move
from azul.types import RewardTiming
from azul.train import rl_utils


class Sink:

    def __init__(self):
        self.game_uuid_list: list[np.ndarray] = []
        self.s_labels: np.ndarray | None = None
        self.s_list: list[np.ndarray] = []
        self.a_list: list[int] = []
        self.a_mask_list: list[np.ndarray] = []
        self.R_list: list[float] = []
        self.Q_chosen_list: list[float] = []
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
        Q_chosen: float,
        s2: np.ndarray,
        done: bool,
        a2_mask: np.ndarray,
    ):
        self.game_uuid_list.append(game_uuid)
        self.s_list.append(s)
        self.a_list.append(a)
        self.a_mask_list.append(a_mask)
        self.R_list.append(R)
        self.Q_chosen_list.append(Q_chosen)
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
            f.create_dataset("Q_chosen", data=np.array(self.Q_chosen_list, dtype=np.float32))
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
            "Q_chosen": tf.convert_to_tensor(self.Q_chosen_list),
            "s2": tf.convert_to_tensor(self.s2_list),
            "done": tf.convert_to_tensor(self.done_list),
            "a2_mask": tf.convert_to_tensor(self.a2_mask_list),
        }

    def __iter__(self):
        n = len(self.s_list)  # assume all lists have the same length
        for i in range(n):
            yield {
                "game_uuid": self.game_uuid_list[i],
                "s": self.s_list[i],
                "a": self.a_list[i],
                "a_mask": self.a_mask_list[i],
                "R": self.R_list[i],
                "Q_chosen": self.Q_chosen_list[i],
                "s2": self.s2_list[i],
                "a2_mask": self.a2_mask_list[i],
                "done": self.done_list[i],
            }


class RingBuffer:

    def __init__(self, max_size: int = 10000, S: int = 96, A: int = 180):
        self.max_size: int = max_size
        self.S: int = S
        self.A: int = A
        self.game_uuid: np.ndarray = np.zeros((max_size, ), dtype="S8")
        self.s_labels: np.ndarray = np.zeros((S, ), dtype="S20")
        self.s: np.ndarray = np.zeros((max_size, S), dtype=np.float32)
        # TODO: add a_labels
        self.a: np.ndarray = np.zeros((max_size, ), dtype=np.int32)
        self.a_mask: np.ndarray = np.zeros((max_size, A), dtype=np.bool_)
        self.R: np.ndarray = np.zeros((max_size), dtype=np.float32)
        self.Q_chosen: np.ndarray = np.zeros((max_size), dtype=np.float32)
        self.s2: np.ndarray = np.zeros((max_size, S), dtype=np.float32)
        self.a2_mask: np.ndarray = np.zeros((max_size, A), dtype=np.bool_)
        self.done: np.ndarray = np.zeros((max_size, ), dtype=np.float32)
        self.size: int = 0
        self.idx: int = -1  # Start at -1 so first increment brings it to 0

    def add(
        self,
        game_uuid: str,
        s: np.ndarray,
        a: int,
        a_mask: np.ndarray,
        R: float,
        Q_chosen: float,
        s2: np.ndarray,
        a2_mask: np.ndarray,
        done: bool,
    ):
        assert s.shape == (self.S, )
        assert a_mask.shape == (self.A, )
        assert s2.shape == (self.S, )
        assert a2_mask.shape == (self.A, )
        self._increment_idx()
        self.game_uuid[self.idx] = game_uuid
        self.s[self.idx] = s
        self.a[self.idx] = a
        self.a_mask[self.idx] = a_mask
        self.R[self.idx] = R
        self.Q_chosen[self.idx] = Q_chosen
        self.s2[self.idx] = s2
        self.a2_mask[self.idx] = a2_mask
        self.done[self.idx] = done
        self._increment_size()

    def _increment_idx(self):
        self.idx += 1
        self.idx %= self.max_size

    def _increment_size(self):
        if self.size < self.max_size:
            self.size += 1

    def to_hdf5(self, file_path: str):
        with h5py.File(file_path, "w") as f:
            f.create_dataset("game_uuid", data=self.game_uuid)
            s_dataset = f.create_dataset("s", data=self.s)
            f.create_dataset("a", data=self.a)
            f.create_dataset("a_mask", data=self.a_mask)
            f.create_dataset("R", data=np.array(self.R, dtype=np.float32))
            f.create_dataset("Q_chosen", data=np.array(self.Q_chosen, dtype=np.float32))
            s2_dataset = f.create_dataset("s2", data=self.s2)
            f.create_dataset("a2_mask", data=self.a2_mask)
            f.create_dataset("done", data=self.done)
            s_dataset.attrs["labels"] = self.s_labels
            s2_dataset.attrs["labels"] = self.s_labels

    def sample_batch(self, batch_size: int = 64) -> dict[str, tf.Tensor]:
        batch_size = min(batch_size, self.size)
        indices = np.random.choice(self.size, size=batch_size, replace=True)
        return {
            "game_uuid": tf.convert_to_tensor(self.game_uuid[indices]),
            "s": tf.convert_to_tensor(self.s[indices]),
            "a": tf.convert_to_tensor(self.a[indices]),
            "a_mask": tf.convert_to_tensor(self.a_mask[indices]),
            "R": tf.convert_to_tensor(self.R[indices]),
            "Q_chosen": tf.convert_to_tensor(self.Q_chosen[indices]),
            "s2": tf.convert_to_tensor(self.s2[indices]),
            "a2_mask": tf.convert_to_tensor(self.a2_mask[indices]),
            "done": tf.convert_to_tensor(self.done[indices]),
        }


class RecordingPlayer:

    def __init__(
            self,
            base_player: AdvancePlayer,
            enabled: bool = True,
            reward_timing: RewardTiming = RewardTiming.IMMEDIATE,
    ):
        self._base = base_player
        self.sink = Sink()
        self.enabled = enabled
        self.reward_timing = reward_timing

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        move = self._base.SelectMove(moves, game_state)
        if self.enabled:
            s, s_labels = rl_utils.encode_state(game_state, player_id=self._base.id)
            a = rl_utils.encode_action(move)
            a_mask = rl_utils.encode_legal_mask(moves)
            if self.reward_timing == RewardTiming.IMMEDIATE:
                R = rl_utils.reward_for_move(game_state=game_state, move=move, player_id=self._base.id)
            else:
                R = 0.0  # delayed reward to be filled later
            # Get Q-value from DQNPlayer if available
            Q_chosen = getattr(self._base, 'last_q_chosen', float('nan'))
            s2 = np.zeros_like(s)  # added later from outside after the move is applied
            a2_mask = np.zeros_like(a_mask)  # added later from outside after the move is applied
            done = False  # added later from outside after the game ends
            self.sink.add(
                game_uuid=game_state.game_uuid,
                s=s,
                a=a,
                a_mask=a_mask,
                R=R,
                Q_chosen=Q_chosen,
                s2=s2,
                a2_mask=a2_mask,
                done=done,
            )
            if s_labels is not None and self.sink.s_labels is None:
                self.sink.s_labels = s_labels
        return move

    def accumulate_last_reward(self, score_change: int | float):
        """Accumulate additional reward for the most recent move with actual score change."""
        if self.enabled and self.reward_timing == RewardTiming.DELAYED and len(self.sink.R_list) > 0:
            self.sink.R_list[-1] += float(score_change)

    def __getattr__(self, name):
        # Called only if attribute is not found on RecordingPlayer
        return getattr(self._base, name)
