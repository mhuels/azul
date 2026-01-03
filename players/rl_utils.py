import numpy as np
import tensorflow as tf
import keras

from model import GameState, Move
from utils import MoveType, Tile


def encode_state(game_state: GameState, normalize: bool = True) -> np.ndarray:
    """
    :return: flattened observation vector
    :rtype: ndarray (shape=(N,))
    """
    num_factories = game_state.NUM_FACTORIES[0]
    num_colors = len(Tile)
    matrix_factories = np.zeros((num_factories, num_colors), dtype=np.float32)
    for f_id, factory in enumerate(game_state.factories):
        for color_id, count in factory.tiles.items():
            matrix_factories[f_id, color_id] = count
    matrix_center = np.zeros((1, num_colors), dtype=np.float32)
    for color_id, count in game_state.centre_pool.tiles.items():
        matrix_center[0, color_id] = count
    matrix_1st_player = np.array([1.0 if game_state.first_player_taken else 0.0], dtype=np.float32)
    player1 = game_state.players[0]
    matrix_pattern_color = np.zeros((len(player1.lines_tile), num_colors), dtype=np.float32)
    for line_idx, tile_type in enumerate(player1.lines_tile):
        if tile_type != -1:
            matrix_pattern_color[line_idx, tile_type] = 1.0
    matrix_pattern_fill = np.array(player1.lines_number, dtype=np.float32)
    # TODO: wall
    # TODO: floor line
    # TODO: score
    # TODO: opponent info
    if normalize:
        matrix_factories /= GameState.NUM_ON_FACTORY  # [0,1]
        matrix_center /= 5  # roughly [0,1], usually not more than 5 tiles of one color in centre
        matrix_pattern_fill /= np.array([i + 1 for i in range(5)], dtype=np.float32)  # [0,1]
    matrix = np.concatenate([
        m.flatten() for m in [
            matrix_factories,
            matrix_center,
            matrix_1st_player,
            matrix_pattern_color,
            matrix_pattern_fill,
        ]
    ])
    return matrix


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


def policy(model: keras.Model, obs: np.ndarray, mask: np.ndarray) -> int:
    """
    :type obs: np.ndarray (shape=(N,))
    :type mask: np.ndarray (shape=(num_actions,))
    :return: action index
    :rtype: tuple (source_idx, color_idx, line_idx)
    """
    if not mask.any():
        raise ValueError("No legal actions in mask.")
    obs_tf = tf.convert_to_tensor(obs[np.newaxis, :], dtype=tf.float32)  # shape (1, N)
    logits_tf = model(obs_tf)[0]
    logits = logits_tf.numpy()
    masked_logits = logits + np.log(mask)  # large negative value to mask out illegal actions
    action_idx = int(np.argmax(masked_logits))
    return action_idx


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
    dummy_state = GameState(num_players=2)
    dummy_obs = encode_state(dummy_state)
    dummy_mask = encode_legal_mask([])
    model = keras.Sequential([
        keras.layers.Input(shape=dummy_obs.shape, dtype=tf.float32),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(len(dummy_mask), activation=None),  # logits
    ])
    model.build()
    return model
