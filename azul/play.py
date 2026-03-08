# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from upstream Azul projects in chronological order:
# 1) Michelle Blom's AZUL repository.
# 2) Guang Hu and Ruihan Zhang's AZUL fork.
# Original upstream path in Guang Hu/Zhang fork: runner.py.
# Modified in this repository by Marcel Hülsberg, 2026.
# Summary of local modifications:
# - Replaced legacy script-style runner with typed `run(...)` orchestration.
# - Removed legacy replay/load-agent/log-file code paths and `optparse`-based CLI handling.
# - Added `PlayerSpec` resolution for `interactive`/`naive`/`dqn` player modes.
# - Added registered-model alias/default resolution (`dqn:vN`, `dqn:dev`, explicit model paths).
# - Extended `run(...)` parameters for training/evaluation reuse (e.g. `epsilon`, `reward_timing`).
# - Added per-game recording sink updates and aggregated KPI reporting across runs.
"""Runtime orchestration for the `azul play` command."""

from pathlib import Path
import secrets
from dataclasses import dataclass

from tqdm import tqdm

from azul.config import get_models_dir
from azul.engine.advance_model import AdvanceGameRunner, AdvancePlayer
from azul.players.interactive_player import InteractivePlayer
from azul.ui.displayer import GUIGameDisplayer, TextGameDisplayer
from azul.players.dqn_player import DQNPlayer
from azul.players.naive_player import NaivePlayer
from azul.players.recording_player import RecordingPlayer, Sink
from azul.train import rl_utils
from azul.train.custom_imports import keras
from azul.types import DisplayerMode, PlayerType, RewardTiming

REGISTERED_MODELS_DIR = Path("models_registered")


@dataclass
class PlayerSpec:
    player_type: PlayerType
    model: Path | keras.Model | None = None
    display_name: str | None = None

    @classmethod
    def from_cli(cls, raw: str, option_name: str) -> "PlayerSpec":
        dqn_prefix = f"{PlayerType.DQN.value}:"
        if raw == PlayerType.DQN.value:
            raw = f"{PlayerType.DQN.value}:v{_find_latest_registered_model_version(option_name)}"
        if raw == f"{PlayerType.DQN.value}:dev":
            raw = f"{PlayerType.DQN.value}:{_find_latest_local_model_path()}"
        if raw.startswith(dqn_prefix):
            model_ref = raw[len(dqn_prefix):].strip()
            if model_ref == "":
                raise ValueError(f"Invalid value for {option_name}: 'dqn:' requires a non-empty model path.")
            resolved_model = _resolve_dqn_model_ref(model_ref, option_name)
            return cls(
                player_type=PlayerType.DQN,
                model=resolved_model,
                display_name=_format_dqn_display_name(model_ref, raw),
            )
        try:
            return cls(player_type=PlayerType(raw), display_name=raw)
        except ValueError as e:
            raise ValueError(f"Invalid value for {option_name}: '{raw}'. "
                             "Use one of: interactive, naive, dqn, dqn:vN, dqn:dev, dqn:<path/to/model.keras>.") from e

    def resolve_model(self) -> None:
        if self.player_type != PlayerType.DQN:
            self.model = None
            return
        source_model = self.model if self.model is not None else _find_default_registered_model_path()
        if isinstance(source_model, Path):
            self.model = keras.models.load_model(source_model.expanduser())
            return
        self.model = source_model


def run(p1: PlayerSpec | None = None,
        p2: PlayerSpec | None = None,
        num_games: int = 1,
        seeds: list[int] | None = None,
        epsilon: float = 0.,
        reward_timing: RewardTiming = RewardTiming.IMMEDIATE,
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
    if p1 is None:
        p1 = PlayerSpec(player_type=PlayerType.DQN, display_name=PlayerType.DQN.value)
    if p2 is None:
        p2 = PlayerSpec(player_type=PlayerType.NAIVE, display_name=PlayerType.NAIVE.value)

    has_interactive_player = (p1.player_type == PlayerType.INTERACTIVE or p2.player_type == PlayerType.INTERACTIVE)
    if has_interactive_player and displayer == DisplayerMode.NONE:
        raise ValueError("Interactive players require a visible displayer (use 'text' or 'gui', not 'none').")
    move_time_limit = None if has_interactive_player else 1

    if displayer is DisplayerMode.GUI:
        displayer_ = GUIGameDisplayer(delay, keep_console_focus=has_interactive_player)
    elif displayer is DisplayerMode.TEXT:
        displayer_ = TextGameDisplayer()
    else:
        displayer_ = None

    p1.resolve_model()
    p2.resolve_model()
    p1_base_player = _build_player(
        player_spec=p1,
        player_id=0,
        epsilon=epsilon,
        displayer_=displayer_,
    )
    p2_base_player = _build_player(
        player_spec=p2,
        player_id=1,
        epsilon=epsilon,
        displayer_=displayer_,
    )
    players = [
        RecordingPlayer(p1_base_player, enabled=True, reward_timing=reward_timing),
        p2_base_player,
    ]
    games_results = [(0, 0, 0, 0, 0, 0, 0)]
    players_names = [p1.display_name or p1.player_type.value, p2.display_name or p2.player_type.value]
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
            players[0].sink.s2_list[-1] = rl_utils.encode_state(gr.game_state, player_id=players[0].id)[0]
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


def _build_player(player_spec: PlayerSpec, player_id: int, epsilon: float, displayer_) -> AdvancePlayer:
    player_type = player_spec.player_type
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
    if player_spec.model is None:
        raise ValueError("DQN player requested but no model is available.")
    return DQNPlayer(player_id, model=player_spec.model, epsilon=epsilon)


def _find_latest_local_model_path() -> Path:
    models_dir = get_models_dir()
    model_paths = [path for path in models_dir.glob("*.keras") if path.is_file()]
    if not model_paths:
        raise FileNotFoundError(
            f"No model file found in '{models_dir}' (*.keras). "
            "Specify one explicitly using --p1 dqn:<path/to/model.keras> or --p2 dqn:<path/to/model.keras>.")
    return max(model_paths, key=lambda path: path.stat().st_mtime)


def _resolve_dqn_model_ref(model_ref: str, option_name: str) -> Path:
    if len(model_ref) >= 2 and model_ref.startswith("v") and model_ref[1:].isdigit():
        alias_path = REGISTERED_MODELS_DIR / f"dqn_{model_ref}.keras"
        if not alias_path.is_file():
            raise FileNotFoundError(f"Registered model alias '{PlayerType.DQN.value}:{model_ref}' for {option_name} "
                                    f"not found (expected file: '{alias_path}').")
        return alias_path
    return Path(model_ref)


def _find_default_registered_model_path() -> Path:
    return REGISTERED_MODELS_DIR / f"dqn_v{_find_latest_registered_model_version('default dqn player')}.keras"


def _find_latest_registered_model_version(option_name: str) -> int:
    versions = sorted(
        int(path.stem.replace("dqn_v", "", 1)) for path in REGISTERED_MODELS_DIR.glob("dqn_v*.keras")
        if path.is_file() and path.stem.replace("dqn_v", "", 1).isdigit())
    if not versions:
        raise FileNotFoundError(f"No registered model file found in '{REGISTERED_MODELS_DIR}' (expected dqn_v*.keras) "
                                f"for {option_name}.")
    return versions[-1]


def _format_dqn_display_name(model_ref: str, raw: str) -> str:
    if len(model_ref) >= 2 and model_ref.startswith("v") and model_ref[1:].isdigit():
        return raw
    stem = Path(model_ref).stem
    if len(stem) > 15:
        return f"{stem[:15]}..."
    return stem
