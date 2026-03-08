# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np

from azul.engine.model import GameState, Move
from azul.train.custom_imports import keras, tf
from azul.engine.utils import MoveType, Tile


def encode_state(game_state: GameState, player_id: int = 0, normalize: bool = True) -> np.ndarray:
    """
    :return: flattened state vector
    :rtype: ndarray (shape=(N,))
    """
    num_factories = game_state.NUM_FACTORIES[0]
    num_colors = len(Tile)
    matrices: dict[str, np.ndarray] = {}
    labels: dict[str, np.ndarray] = {}
    matrices["factories"] = np.zeros((num_factories, num_colors), dtype=np.float32)
    labels["factories"] = np.zeros((num_factories, num_colors), dtype=object)
    for f_id, factory in enumerate(game_state.factories):
        for color_id, count in factory.tiles.items():
            matrices["factories"][f_id, color_id] = count
            labels["factories"][f_id, color_id] = f"factory{f_id}_color{color_id}"
    matrices["center"] = np.zeros((1, num_colors), dtype=np.float32)
    labels["center"] = np.zeros((1, num_colors), dtype=object)
    for color_id, count in game_state.centre_pool.tiles.items():
        matrices["center"][0, color_id] = count
        labels["center"][0, color_id] = f"center_color{color_id}"
    matrices["1st_player_taken"] = np.array([1.0 if game_state.first_player_taken else 0.0], dtype=np.float32)
    labels["1st_player_taken"] = np.array(["1st_player_taken"], dtype=object)
    player_state = game_state.players[player_id]
    matrices["pattern_color"] = np.zeros((len(player_state.lines_tile), num_colors), dtype=np.float32)
    labels["pattern_color"] = np.zeros((len(player_state.lines_tile), num_colors), dtype=object)
    for line_idx, tile_type in enumerate(player_state.lines_tile):
        if tile_type != -1:
            matrices["pattern_color"][line_idx, tile_type] = 1.0
        for color_id in range(num_colors):
            labels["pattern_color"][line_idx, color_id] = f"line{line_idx}_color{color_id}"
    matrices["pattern_fill"] = np.array(player_state.lines_number, dtype=np.float32)
    labels["pattern_fill"] = np.array([f"line{idx}_fill" for idx in range(len(player_state.lines_number))], dtype=object)
    matrices["wall"] = player_state.grid_state.astype(np.float32)
    labels["wall"] = np.zeros((5, 5), dtype=object)
    for line_idx in range(5):
        for col_idx in range(5):
            labels["wall"][line_idx, col_idx] = f"wall_line{line_idx}_col{col_idx}"
    matrices["floor"] = np.array([player_state.floor], dtype=np.float32)
    labels["floor"] = np.array([f"floor{i}" for i in range(len(player_state.floor))], dtype=object)
    matrices["score"] = np.array([player_state.score], dtype=np.float32)
    labels["score"] = np.array(["score"], dtype=object)
    # TODO: opponent info
    matrices["round_count"] = np.array([game_state.round_count], dtype=np.float32)
    labels["round_count"] = np.array(["round_count"], dtype=object)
    matrices["move_count_in_round"] = np.array([game_state.move_count_in_round], dtype=np.float32)
    labels["move_count_in_round"] = np.array(["move_count_in_round"], dtype=object)
    # TODO: tiles in bag (of each color)
    if normalize:
        matrices["factories"] /= GameState.NUM_ON_FACTORY  # [0,1]
        matrices["center"] /= 5  # roughly [0,1], usually not more than 5 tiles of one color in centre
        matrices["pattern_fill"] /= np.array([i + 1 for i in range(5)], dtype=np.float32)  # [0,1]
        matrices["score"] /= 100.  # roughly [0,1], usually not more than 100 points
        matrices["round_count"] /= 5.  # roughly [0,1], usually not more than 5 rounds
        matrices["move_count_in_round"] /= (num_factories * game_state.NUM_ON_FACTORY)  # [0,1]
        # max moves in a round (very rare, only possible if each factory has all tiles from different colors)
    s = np.concatenate([matrix.flatten() for matrix in matrices.values()])
    s_labels = np.concatenate([label.flatten() for label in labels.values()])
    return s, s_labels


def reward_for_move(game_state: GameState, move: Move, player_id: int = 0, prepay_ratio: float = 0.5) -> float:
    assert 0.0 <= prepay_ratio <= 1.0
    reward = 0.
    move_type, fid, tgrab = move
    pline_dest = tgrab.pattern_line_dest  # also row index in wall
    player_state = game_state.players[player_id]
    col = int(player_state.grid_scheme[pline_dest, tgrab.tile_type])
    expected_reward_for_line_completion = float(
        player_state._score_for_placing_tile(row=pline_dest, col=col) +
        player_state._EndOfGameScoreForPlacingTile(row=pline_dest, col=col))
    # TODO: account for other completed tiles in this round
    # Reward for filling pattern line (prepayment)
    ratio_finished = float(tgrab.num_to_pattern_line) / player_state.lines_capacity[pline_dest]
    reward += prepay_ratio * ratio_finished * expected_reward_for_line_completion
    # Final reward for completing a line (remaining payment)
    if player_state.lines_number[pline_dest] + tgrab.num_to_pattern_line >= player_state.lines_capacity[pline_dest]:
        reward += (1 - prepay_ratio) * ratio_finished * expected_reward_for_line_completion
    # Penalty for floor line (assumption: immediate penalty, not end-of-round)
    num_to_floor = tgrab.num_to_floor_line
    if not game_state.first_player_taken and move_type == MoveType.TAKE_FROM_CENTRE:
        num_to_floor += 1  # first player token also goes to floor line
    penalty = player_state._penalty_for_placing_floor_tiles(num_to_floor)
    reward += penalty  # penalty is already negative, so we add it
    # TODO: negative reward can't be larger than current score
    return reward


def encode_legal_mask(moves: list[Move]) -> np.ndarray:
    """
    :rtype: ndarray (shape=(num_actions,))
    """
    num_sources = 5 + 1  # 5 factories + centre
    num_colors = len(Tile)
    num_lines = 5 + 1  # 5 pattern lines + floor line
    mask = np.zeros((num_sources * num_colors * num_lines), dtype=np.float32)
    for move_type, fid, tgrab in moves:
        source_idx = fid if move_type == MoveType.TAKE_FROM_FACTORY else num_sources - 1
        color_idx = tgrab.tile_type
        line_idx = tgrab.pattern_line_dest if tgrab.num_to_pattern_line > 0 else num_lines - 1
        action_id = encode_action_id(source_idx, color_idx, line_idx)
        mask[action_id] = 1.0
    return mask


def encode_action_id(source_idx: int,
                     color_idx: int,
                     line_idx: int,
                     num_sources: int = 6,
                     num_colors: int = 5,
                     num_lines: int = 6) -> int:
    return (source_idx * num_colors + color_idx) * num_lines + line_idx


def decode_action_id(single_id: int,
                     num_sources: int = 6,
                     num_colors: int = 5,
                     num_lines: int = 6) -> tuple[int, int, int]:
    line_idx = single_id % num_lines
    single_id //= num_lines
    color_idx = single_id % num_colors
    source_idx = single_id // num_colors
    return source_idx, color_idx, line_idx


def policy(model: keras.Model, s: np.ndarray, mask: np.ndarray, epsilon: float = 0.) -> tuple[int, float]:
    """
    :type s: np.ndarray (shape=(N,))
    :type mask: np.ndarray (shape=(num_actions,))
    :return: action index and Q-value of chosen action
    :rtype: tuple[int, float]
    """
    if not mask.any():
        raise ValueError("No legal actions in mask.")
    s_tf = tf.convert_to_tensor(s[np.newaxis, :], dtype=tf.float32)  # shape (1, N)
    q_tf = model(s_tf)[0]
    q_masked_tf = tf.where(mask, q_tf, -1e9)
    if epsilon > 0. and np.random.rand() < epsilon:
        legal_actions = np.where(mask)[0]
        a = int(np.random.choice(legal_actions))
    else:
        a = int(tf.argmax(q_masked_tf))
    q_chosen = float(q_tf[a].numpy())
    return a, q_chosen


def decode_action(action_idx: int, moves: list[Move]) -> Move:
    num_sources = 5 + 1  # 5 factories + centre
    num_lines = 5 + 1  # 5 pattern lines + floor line
    for move in moves:
        move_type, fid, tgrab = move
        source_idx = fid if move_type == MoveType.TAKE_FROM_FACTORY else num_sources - 1
        color_idx = tgrab.tile_type
        line_idx = tgrab.pattern_line_dest if tgrab.num_to_pattern_line > 0 else num_lines - 1
        if encode_action_id(source_idx, color_idx, line_idx) == action_idx:
            return move
    else:
        raise ValueError("Decoded action not found in legal moves")


def encode_action(move: Move) -> int:
    move_type, fid, tgrab = move
    num_sources = 5 + 1  # 5 factories + centre
    num_lines = 5 + 1  # 5 pattern lines + floor line
    source_idx = fid if move_type == MoveType.TAKE_FROM_FACTORY else num_sources - 1
    color_idx = int(tgrab.tile_type)
    line_idx = tgrab.pattern_line_dest if tgrab.num_to_pattern_line > 0 else num_lines - 1
    action_id = encode_action_id(source_idx, color_idx, line_idx)
    return action_id


def initialize_model() -> keras.Model:
    dummy_gamestate = GameState(num_players=2)
    dummy_s, _ = encode_state(dummy_gamestate)
    dummy_mask = encode_legal_mask([])
    model = keras.Sequential([
        keras.layers.Input(shape=dummy_s.shape, dtype=tf.float32),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(len(dummy_mask), activation=None),  # logits
    ])
    model.build()
    return model
