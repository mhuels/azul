# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from azul.engine.model import GameState
from azul.train import rl_utils


def test_action_id_encoding_decoding():
    for source_idx in range(6):
        for color_idx in range(5):
            for line_idx in range(6):
                action_id = rl_utils.encode_action_id(source_idx, color_idx, line_idx)
                decoded_source, decoded_color, decoded_line = rl_utils.decode_action_id(action_id)
                assert (source_idx, color_idx, line_idx) == (decoded_source, decoded_color, decoded_line)


def test_encode_state_uses_selected_player_perspective():
    game_state = GameState(num_players=2)
    game_state.players[0].score = 10
    game_state.players[1].score = 25
    game_state.players[0].lines_number[0] = 1
    game_state.players[1].lines_number[0] = 0

    s0, labels0 = rl_utils.encode_state(game_state, player_id=0)
    s1, labels1 = rl_utils.encode_state(game_state, player_id=1)

    score_idx0 = int(np.where(labels0 == "score")[0][0])
    score_idx1 = int(np.where(labels1 == "score")[0][0])
    fill_idx0 = int(np.where(labels0 == "line0_fill")[0][0])
    fill_idx1 = int(np.where(labels1 == "line0_fill")[0][0])

    assert score_idx0 == score_idx1
    assert fill_idx0 == fill_idx1
    assert s0[score_idx0] == 0.10
    assert s1[score_idx1] == 0.25
    assert s0[fill_idx0] == 1.0
    assert s1[fill_idx1] == 0.0
