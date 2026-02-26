import argparse
from enum import StrEnum
from pathlib import Path
import secrets

from tqdm import tqdm

from advance_model import AdvanceGameRunner
from displayer import GUIGameDisplayer, TextGameDisplayer
from players import rl_utils
from players.custom_imports import keras
from players.dqn_player import DQNPlayer
from players.naive_player import NaivePlayer
from players.recording_player import RecordingPlayer, RewardMethod, Sink


class DisplayerMode(StrEnum):
    GUI = "gui"
    TEXT = "text"
    NONE = "none"


def run(model: Path | keras.Model | None,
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
    if model is None:
        model = _find_default_model_path()
    if isinstance(model, Path):
        model = keras.models.load_model(model)
    players = [
        RecordingPlayer(DQNPlayer(0, model=model, epsilon=epsilon), enabled=True, reward_method=reward_method),
        NaivePlayer(1),
    ]
    games_results = [(0, 0, 0, 0, 0, 0, 0)]
    players_names = [type(player).__name__.replace(" ", "_") for player in players]
    if seeds is None:
        seeds = [secrets.randbits(64) for _ in range(num_games)]

    if displayer is DisplayerMode.GUI:
        displayer_ = GUIGameDisplayer(delay)
    elif displayer is DisplayerMode.TEXT:
        displayer_ = TextGameDisplayer()
    else:
        displayer_ = None

    for i in tqdm(range(num_games), desc=progress_desc, disable=not show_progress):
        gr = AdvanceGameRunner(players, seed=seeds[i], displayer=displayer_, players_namelist=players_names)
        replay = gr.Run()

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
        r_score = replay[0][0]
        b_score = replay[1][0]
        r_total = r_total + r_score
        b_total = b_total + b_score
        if r_score == b_score:
            tie = tie + 1
        elif r_score < b_score:
            b_win = b_win + 1
        else:
            r_win = r_win + 1
        games_results.append((r_score, b_score, r_total, b_total, r_win, b_win, tie))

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


def run_simple(model: keras.Model,
               num_games: int = 1,
               seeds: list[int] | None = None,
               epsilon: float = 0.,
               reward_method: RewardMethod = "immediate",
               verbose: bool = False,
               show_progress: bool = True,
               progress_desc: str = "Running games") -> tuple[Sink, dict]:
    """
    :return: the Sink object containing recorded data from the DQN player,
             and a dict of KPIs from the games played
    :rtype: tuple[Sink, dict]
    """
    players = [
        RecordingPlayer(DQNPlayer(0, model=model, epsilon=epsilon), enabled=True, reward_method=reward_method),
        NaivePlayer(1),
    ]
    games_results = [(0, 0, 0, 0, 0, 0, 0)]
    if seeds is None:
        seeds = [secrets.randbits(64) for _ in range(num_games)]

    for i in tqdm(range(num_games), desc=progress_desc, disable=not show_progress):
        gr = AdvanceGameRunner(players,
                               seed=seeds[i],
                               time_limit=1,
                               warning_limit=3,
                               displayer=None,
                               players_namelist=["red", "blue"])
        replay = gr.Run()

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
        r_score = replay[0][0]
        b_score = replay[1][0]
        r_total = r_total + r_score
        b_total = b_total + b_score
        if r_score == b_score:
            tie = tie + 1
        elif r_score < b_score:
            b_win = b_win + 1
        else:
            r_win = r_win + 1
        games_results.append((r_score, b_score, r_total, b_total, r_win, b_win, tie))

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


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(
        model=args.model,
        num_games=args.num_games,
        seeds=args.seeds,
        epsilon=0.,
        reward_method="delayed",
        displayer=args.displayer,
        delay=args.delay,
        verbose=not args.quiet,
        show_progress=not args.quiet,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Azul games using a DQN model against the naive player")
    parser.add_argument(
        "--model-path",
        dest="model",
        type=Path,
        help="Path to the Keras model file (defaults to newest models/*.keras)",
    )
    parser.add_argument("-m", "--num-games", type=int, default=1, help="Number of games to run")
    parser.add_argument("--displayer",
                        type=DisplayerMode,
                        choices=list(DisplayerMode),
                        default=DisplayerMode.GUI,
                        help="Display mode: gui, text, or none")
    parser.add_argument("--delay", type=float, default=0, help="GUI delay in seconds")
    parser.add_argument("--quiet", action="store_true", help="Disable GUI/game display output")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Fixed seeds (None means random each)")
    return parser


def _find_default_model_path() -> Path:
    models_dir = Path("models")
    model_paths = [path for path in models_dir.glob("*.keras") if path.is_file()]
    if not model_paths:
        raise FileNotFoundError("No model file found in 'models/' (*.keras). Specify one explicitly with --model-path.")
    return max(model_paths, key=lambda path: path.stat().st_mtime)


if __name__ == '__main__':
    raise SystemExit(main())
