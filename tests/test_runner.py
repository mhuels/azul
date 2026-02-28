import types

import numpy as np

from azul import runner


def _patch_runner(monkeypatch):

    class FakeSink:

        def __init__(self):
            self.s_list = [np.zeros((1, 1))]
            self.a_list = [0]
            self.a_mask_list = [np.array([True])]
            self.R_list = [1.0]
            self.Q_chosen_list = [0.5]
            self.s2_list = [np.zeros((1, 1))]
            self.a2_mask_list = [np.array([False])]
            self.done_list = [False]

    class FakeRecordingPlayer:

        def __init__(self, *_args, **_kwargs):
            self.sink = FakeSink()

    class FakeGameRunner:

        def __init__(self, players, **_kwargs):
            self.game_state = object()
            self.players_namelist = ["red", "blue"]
            self._players = players

        def Run(self):
            return {0: (5, None), 1: (3, None)}

    monkeypatch.setattr(runner, "DQNPlayer", lambda *_a, **_k: object())
    monkeypatch.setattr(runner, "NaivePlayer", lambda *_a, **_k: object())
    monkeypatch.setattr(runner, "RecordingPlayer", FakeRecordingPlayer)
    monkeypatch.setattr(runner, "AdvanceGameRunner", FakeGameRunner)
    monkeypatch.setattr(runner.rl_utils, "encode_state", lambda _gs: (np.zeros((1, 1)), None))


def test_run_simple_smoke(monkeypatch):
    _patch_runner(monkeypatch)
    sink, kpis = runner.run(model=object(), num_games=1, show_progress=False)
    assert sink.done_list == [True] and kpis["red_avg_score"] == 5 and kpis["red_win_rate"] == 1.0
