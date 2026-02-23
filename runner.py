import os
import secrets
import time
from datetime import datetime

from tqdm import tqdm

from advance_model import AdvanceGameRunner
from displayer import GUIGameDisplayer, TextGameDisplayer
from players import rl_utils
from players.custom_imports import keras
from players.dqn_player import DQNPlayer
from players.naive_player import NaivePlayer
from players.recording_player import RecordingPlayer, RewardMethod, Sink


def run(options):
    players_names = []
    players = [
        # NaivePlayer(0),
        RecordingPlayer(DQNPlayer(0, model=keras.models.load_model(options.modelPath)),
                        enabled=options.saveDecisionData,
                        reward_method="delayed"),
        # DQNPlayer(0, model=keras.models.load_model(options.modelPath)),
        NaivePlayer(1),
    ]
    random_seed = 90054
    warnning_time = 1
    num_of_warning = 3
    file_path = ""
    games_results = [(0, 0, 0, 0, 0, 0, 0)]

    # text displayer, will disable GUI
    displayer = GUIGameDisplayer(options.delay)
    if options.textgraphics:
        displayer = TextGameDisplayer()
    elif options.quiet or options.superQuiet:
        displayer = None
    # elif options.quiet:
    #     import textDisplay
    #     args['display'] = textDisplay.NullGraphics()
    # elif options.super_quiet:
    #     import textDisplay
    #     args['display'] = textDisplay.NullGraphics()
    #     args['muteAgents'] = True

    players_names.append(options.redName)
    players_names.append(options.blueName)
    for i in range(2):
        players_names[i] = players_names[i].replace(" ", "_")

    random_seed = options.setRandomSeed
    warnning_time = options.warningTimeLimit
    num_of_warning = options.numOfWarnings
    file_path = options.output

    for i in range(options.multipleGames):
        if options.setRandomSeed == 90054:
            random_seed = int(str(time.time()).replace('.', ''))

        gr = AdvanceGameRunner(players,
                               seed=random_seed,
                               time_limit=warnning_time,
                               warning_limit=num_of_warning,
                               displayer=displayer,
                               players_namelist=players_names)
        replay = gr.Run()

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
        if not options.superQuiet:
            print("Result of game ({}/{}): Player {} earned {} points; Player {} earned {} points".format(
                i + 1, options.multipleGames, players_names[0], r_score, players_names[1], b_score))
        games_results.append((r_score, b_score, r_total, b_total, r_win, b_win, tie))

    _, _, r_total, b_total, r_win, b_win, tie = games_results[len(games_results) - 1]
    r_avg = r_total / options.multipleGames
    b_avg = b_total / options.multipleGames
    r_win_rate = r_win / options.multipleGames * 100
    b_win_rate = b_win / options.multipleGames * 100
    if not options.superQuiet:
        print(
            "Over {} games: \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}%; \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}%; \nAnd {} games tied."  # noqa
            .format(options.multipleGames, players_names[0], r_avg, r_win, r_win_rate, players_names[1], b_avg,
                    b_win, b_win_rate, tie))
    if options.saveDecisionData:
        if isinstance(player := players[0], RecordingPlayer):
            name = type(player._base).__name__
            decision_file = f"{file_path}/decision_data-{name}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.h5"
            player.sink.to_hdf5(decision_file)
            if not options.superQuiet:
                print("Decision data saved to %s" % decision_file)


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
        # with HidePrint(options.saveLog, file_path, f_name):
        #     replay = gr.Run()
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
        # if verbose:
        #     print("Result of game ({}/{}): Player {} earned {} points; Player {} earned {} points".format(
        #         i + 1, num_games, gr.players_namelist[0], r_score, gr.players_namelist[1], b_score))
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


if __name__ == '__main__':
    raise SystemExit("runner.py CLI has been removed. Use the new azul CLI entrypoint (to be added).")
