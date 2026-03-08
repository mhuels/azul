# SPDX-License-Identifier: GPL-3.0-or-later

from azul.train import rl_utils


def test_action_id_encoding_decoding():
    for source_idx in range(6):
        for color_idx in range(5):
            for line_idx in range(6):
                action_id = rl_utils.encode_action_id(source_idx, color_idx, line_idx)
                decoded_source, decoded_color, decoded_line = rl_utils.decode_action_id(action_id)
                assert (source_idx, color_idx, line_idx) == (decoded_source, decoded_color, decoded_line)
