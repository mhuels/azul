from pathlib import Path
import secrets

from tqdm import tqdm

from azul.config import get_models_dir
from azul.engine.advance_model import AdvanceGameRunner, AdvancePlayer
from azul.players.interactive_player import InteractivePlayer
from azul.ui.displayer import GUIGameDisplayer, TextGameDisplayer
from azul.players.dqn_player import DQNPlayer
from azul.players.naive_player import NaivePlayer
from azul.players.recording_player import RecordingPlayer, RewardMethod, Sink
from azul.train import rl_utils
from azul.train.custom_imports import keras
from azul.types import DisplayerMode, PlayerType


def run(model: Path | keras.Model | None,
        red_player: PlayerType = PlayerType.DQN,
        blue_player: PlayerType = PlayerType.NAIVE,
        red_model: Path | keras.Model | None = None,
        blue_model: Path | keras.Model | None = None,
        num_games: int = 1,
        seeds: list[int] | None = None,
        epsilon: float = 0.,
        reward_method: RewardMethod = "immediate",
        displayer: DisplayerMode = DisplayerMode.GUI,
        delay: float = 0.,
        verbose: bool = False,
        show_progress: bool = True,
        progress_desc: str = "Running games") -> tuple[Sink, dict]:
    """
    :return: the Sink object containing recorded data from the DQN player,
             and a dict of KPIs from the games played
    :rtype: tuple[Sink, dict]
    """
    has_interactive_player = (red_player == PlayerType.INTERACTIVE or blue_player == PlayerType.INTERACTIVE)
    if has_interactive_player and displayer == DisplayerMode.NONE:
        raise ValueError("Interactive players require a visible displayer (use 'text' or 'gui', not 'none').")
    move_time_limit = None if has_interactive_player else 1

    if displayer is DisplayerMode.GUI:
        displayer_ = GUIGameDisplayer(delay, keep_console_focus=has_interactive_player)
    elif displayer is DisplayerMode.TEXT:
        displayer_ = TextGameDisplayer()
    else:
        displayer_ = None

    red_model_loaded, blue_model_loaded = _resolve_models_if_needed(
        model=model,
        red_player=red_player,
        blue_player=blue_player,
        red_model=red_model,
        blue_model=blue_model,
    )
    red_base_player = _build_player(
        player_type=red_player,
        player_id=0,
        model=red_model_loaded,
        epsilon=epsilon,
        displayer_=displayer_,
    )
    blue_base_player = _build_player(
        player_type=blue_player,
        player_id=1,
        model=blue_model_loaded,
        epsilon=epsilon,
        displayer_=displayer_,
    )
    players = [
        RecordingPlayer(red_base_player, enabled=True, reward_method=reward_method),
        blue_base_player,
    ]
    games_results = [(0, 0, 0, 0, 0, 0, 0)]
    players_names = [type(player).__name__.replace(" ", "_") for player in players]
    if seeds is None:
        seeds = [secrets.randbits(64) for _ in range(num_games)]

    try:
        for i in tqdm(range(num_games), desc=progress_desc, disable=not show_progress):
            set_game_progress = getattr(displayer_, "SetGameProgress", None)
            if callable(set_game_progress):
                set_game_progress(i + 1, num_games)
            gr = AdvanceGameRunner(
                players,
                seed=seeds[i],
                time_limit=move_time_limit,
                displayer=displayer_,
                players_namelist=players_names,
            )
            game_result = gr.Run()

            # fill in s2 using s of next move (except for the last move)
            # attention: this includes the action of the opponent as well
            # one could also simulate just the player's own action to get s2
            players[0].sink.s2_list[:-1] = players[0].sink.s_list[1:].copy()
            players[0].sink.a2_mask_list[:-1] = players[0].sink.a_mask_list[1:].copy()
            # fill in s2 and done for the last move
            players[0].sink.done_list[-1] = True
            players[0].sink.s2_list[-1] = rl_utils.encode_state(gr.game_state)[0]
            # last a2_mask can be left as zeros since there are no legal moves after game end

            _, _, r_total, b_total, r_win, b_win, tie = games_results[len(games_results) - 1]
            r_score = game_result[0][0]
            b_score = game_result[1][0]
            r_total = r_total + r_score
            b_total = b_total + b_score
            if r_score == b_score:
                tie = tie + 1
            elif r_score < b_score:
                b_win = b_win + 1
            else:
                r_win = r_win + 1
            games_results.append((r_score, b_score, r_total, b_total, r_win, b_win, tie))
    finally:
        close = getattr(displayer_, "Close", None)
        if callable(close):
            close()

    _, _, r_total, b_total, r_win, b_win, tie = games_results[len(games_results) - 1]
    r_avg = r_total / num_games
    b_avg = b_total / num_games
    r_win_rate = r_win / num_games
    b_win_rate = b_win / num_games
    # Calculate average sum of rewards per game (the return/cumulative reward)
    r_total_sum_of_rewards = sum(players[0].sink.R_list)
    # Calculate average Q-value across all decisions
    r_total_q_chosen = sum(players[0].sink.Q_chosen_list)
    num_decisions = len(players[0].sink.Q_chosen_list)
    kpis = {
        "red_total_score": r_total,
        "blue_total_score": b_total,
        "red_avg_score": r_avg,
        "blue_avg_score": b_avg,
        "red_win_count": r_win,
        "blue_win_count": b_win,
        "red_win_rate": r_win_rate,
        "blue_win_rate": b_win_rate,
        "tie_count": tie,
        "red_total_sum_of_rewards": r_total_sum_of_rewards,
        "red_avg_sum_of_rewards": r_total_sum_of_rewards / num_games,
        "red_total_q_chosen": r_total_q_chosen,
        "red_avg_q_chosen": r_total_q_chosen / num_decisions if num_decisions > 0 else float('nan'),
    }
    if verbose:
        print(
            "Over {} games: \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nAnd {} games tied."  # noqa
            .format(num_games, gr.players_namelist[0], r_avg, r_win, r_win_rate, gr.players_namelist[1], b_avg, b_win,
                    b_win_rate, tie))
    return players[0].sink, kpis


def _resolve_models_if_needed(
    model: Path | keras.Model | None,
    red_player: PlayerType,
    blue_player: PlayerType,
    red_model: Path | keras.Model | None,
    blue_model: Path | keras.Model | None,
) -> tuple[keras.Model | None, keras.Model | None]:
    cache: dict[Path, keras.Model] = {}
    default_model_path: Path | None = None

    def resolve_player_model(player_type: PlayerType, player_model: Path | keras.Model | None) -> keras.Model | None:
        nonlocal default_model_path
        if player_type != PlayerType.DQN:
            return None

        source_model = player_model if player_model is not None else model
        if source_model is None:
            if default_model_path is None:
                default_model_path = _find_default_model_path()
            source_model = default_model_path

        if isinstance(source_model, Path):
            path = source_model.expanduser()
            if path not in cache:
                cache[path] = keras.models.load_model(path)
            return cache[path]
        return source_model

    return (
        resolve_player_model(red_player, red_model),
        resolve_player_model(blue_player, blue_model),
    )


def _build_player(player_type: PlayerType, player_id: int, model: keras.Model | None, epsilon: float,
                  displayer_) -> AdvancePlayer:
    if player_type == PlayerType.INTERACTIVE:
        if displayer_ is None:
            raise ValueError("Interactive players require a visible displayer (use 'text' or 'gui', not 'none').")
        return InteractivePlayer(
            player_id,
            show_state_text=isinstance(displayer_, TextGameDisplayer),
            interactive_io=displayer_.GetInteractiveIO(),
        )
    if player_type == PlayerType.NAIVE:
        return NaivePlayer(player_id)
    if model is None:
        raise ValueError("DQN player requested but no model is available.")
    return DQNPlayer(player_id, model=model, epsilon=epsilon)


def _find_default_model_path() -> Path:
    models_dir = get_models_dir()
    model_paths = [path for path in models_dir.glob("*.keras") if path.is_file()]
    if not model_paths:
        raise FileNotFoundError(
            f"No model file found in '{models_dir}' (*.keras). "
            "Specify one explicitly using --p1 dqn:<path/to/model.keras> or --p2 dqn:<path/to/model.keras>."
        )
    return max(model_paths, key=lambda path: path.stat().st_mtime)
