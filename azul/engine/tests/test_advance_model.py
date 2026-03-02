from azul.engine.advance_model import AdvanceGameRunner, AdvancePlayer
from azul.engine.utils import PlayerTrace


class FirstMovePlayer(AdvancePlayer):

    def SelectMove(self, moves, game_state):
        return moves[0]


def test_advance_game_runner_returns_metadata_and_player_traces():
    seed = 123
    players = [FirstMovePlayer(0), FirstMovePlayer(1)]
    runner = AdvanceGameRunner(
        players,
        seed=seed,
        displayer=None,
        players_namelist=["P0", "P1"],
    )

    result = runner.Run()

    assert isinstance(result, dict)
    assert result["seed"] == seed
    assert result["player_num"] == 2
    assert result["players_namelist"] == ["P0", "P1"]
    assert "warning_positions" in result
    assert "warning_limit" in result

    for player_id in (0, 1):
        assert player_id in result
        score, trace = result[player_id]
        assert isinstance(score, (int, float))
        assert isinstance(trace, PlayerTrace)
        assert score == runner.game_state.players[player_id].score
