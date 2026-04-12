from azul.engine.advance_model import AdvanceGameRunner, AdvancePlayer
from azul.engine.model import GameState
from azul.engine.utils import MoveType, PlayerTrace, Tile, TileGrab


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


def test_centre_first_player_token_uses_next_free_floor_slot():
    game_state = GameState(2)
    player = game_state.players[0]
    for plr in game_state.players:
        plr.player_trace.StartRound()

    player.AddToFloor([Tile.RED])
    for tile in Tile:
        game_state.centre_pool.tiles[tile] = 0
    game_state.centre_pool.total = 0
    game_state.centre_pool.AddTiles(1, Tile.BLUE)

    tile_grab = TileGrab()
    tile_grab.tile_type = Tile.BLUE
    tile_grab.number = 1
    tile_grab.pattern_line_dest = 0
    tile_grab.num_to_pattern_line = 1
    tile_grab.num_to_floor_line = 0

    game_state.ExecuteMove(0, (MoveType.TAKE_FROM_CENTRE, -1, tile_grab))

    assert game_state.next_first_player == 0
    assert player.floor == [1, 1, 0, 0, 0, 0, 0]
    assert player.first_player_token_floor_index == 1
    assert player.floor_tiles == [Tile.RED]
    assert game_state.players[1].floor == [0, 0, 0, 0, 0, 0, 0]
    assert game_state.players[1].first_player_token_floor_index is None
