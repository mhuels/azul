from contextlib import contextmanager
from pathlib import Path

import numpy as np

from azul.train import train_dqn_model as mod


def _patch_train(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.layers = [type("L", (), {"units": 8})(), type("L", (), {"units": 4})(), object()]
            self._weights = [np.array([1.0])]

        def __deepcopy__(self, _memo):
            other = FakeModel()
            other._weights = [w.copy() for w in self._weights]
            return other

        def get_weights(self):
            return [w.copy() for w in self._weights]

        def set_weights(self, weights):
            self._weights = [np.array(w) for w in weights]

        def save(self, path):
            Path(path).write_text("fake-model")

    class FakeRingBuffer:
        def __init__(self, max_size):
            self.max_size = max_size
            self.size = 0

        def add(self, **_kwargs):
            self.size += 1

        def sample_batch(self, batch_size, **_kwargs):
            n = max(1, batch_size)
            return {k: np.zeros((n, 1)) for k in ("s", "a", "R", "s2", "a2_mask", "done")}

        def to_hdf5(self, path):
            Path(path).write_text("fake-buffer")

    class FakePGR:
        def __init__(self, *_args, **_kwargs):
            pass

        def set_weights(self, _model):
            return None

        def run_games(self, num_games, **_kwargs):
            sink = [{"s": 0}]
            kpis = {
                "red_avg_score": 1.0,
                "red_win_rate": 0.5,
                "red_avg_sum_of_rewards": 0.2,
                "red_avg_q_chosen": 0.3,
                "red_total_score": num_games,
                "blue_total_score": 0,
                "red_win_count": 0,
                "blue_win_count": 0,
                "tie_count": 0,
                "red_total_sum_of_rewards": 0.0,
                "red_total_q_chosen": 0.0,
            }
            return sink, kpis

        def close(self):
            return None

    class FakeTqdm:
        def __init__(self, iterable, **_kwargs):
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def set_description(self, _desc):
            return None

    @contextmanager
    def noop_timer(_times, _name):
        yield

    monkeypatch.setattr(mod.rl_utils, "initialize_model", lambda: FakeModel())
    monkeypatch.setattr(mod, "RingBuffer", FakeRingBuffer)
    monkeypatch.setattr(mod, "ParallelGameRunner", FakePGR)
    monkeypatch.setattr(mod, "train_model_n_steps", lambda **_k: np.array([0.1, 0.05], dtype=np.float32))
    monkeypatch.setattr(mod, "calc_loss", lambda **_k: 0.123)
    monkeypatch.setattr(mod, "measure_time", noop_timer)
    monkeypatch.setattr(mod, "tqdm", FakeTqdm)
    monkeypatch.setattr(mod.keras.optimizers, "Adam", lambda *_a, **_k: object())


def test_train_dqn_model_debug_smoke(tmp_path, monkeypatch):
    _patch_train(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert mod.main(debug=True) == 0 and (tmp_path / "models").exists() and (tmp_path / "output").exists()
