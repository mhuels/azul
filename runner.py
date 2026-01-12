import os
import pickle
import secrets
import sys
import tempfile
import time
from datetime import datetime
from multiprocessing import Pool
from optparse import OptionParser

import keras
from tqdm import tqdm

from advance_model import AdvanceGameRunner, ReplayRunner
from displayer import GUIGameDisplayer, TextGameDisplayer
from players import rl_utils
from players.dqn_player import DQNPlayer
from players.imitation_player import ImitationPlayer
from players.naive_player import NaivePlayer
from players.recording_player import RecordingPlayer, Sink


class HidePrint:
    # setting output steam
    def __init__(self, flag, file_path, f_name):
        self.flag = flag
        self.file_path = file_path
        self.f_name = f_name
        self._original_stdout = sys.stdout

    def __enter__(self):
        if self.flag:
            if not os.path.exists(self.file_path):
                os.makedirs(self.file_path)
            sys.stdout = open(self.file_path + "/log-" + self.f_name + ".log", 'w')
            sys.stderr = sys.stdout
        else:
            sys.stdout = open(os.devnull, 'w')
            sys.stderr = sys.stdout

    # Restore
    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout
        sys.stderr = sys.stdout


def run(options):
    players_names = []
    players = [
        # NaivePlayer(0),
        # RecordingPlayer(NaivePlayer(0), enabled=options.saveDecisionData),
        # ImitationPlayer(0),
        DQNPlayer(0, model=keras.models.load_model("models/milestones/DQN_128x128_nrounds=1000_20260111-215139.keras")),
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

    if options.replay is not None:
        if not options.superQuiet:
            print('Replaying recorded game %s.' % options.replay)
        replay_dir = options.replay
        replay_dir = os.path.join(options.output, replay_dir)
        if "." not in replay_dir:
            replay_dir += ".replay"
        replay = pickle.load(open(replay_dir, 'rb'), encoding="bytes")
        ReplayRunner(replay, displayer).Run()
    else:
        for i in range(options.multipleGames):
            f_name = players_names[0] + '-vs-' + players_names[1] + datetime.now().strftime("%d-%b-%Y-%H-%M-%S-%f")

            if options.setRandomSeed == 90054:
                random_seed = int(str(time.time()).replace('.', ''))

            gr = AdvanceGameRunner(players,
                                   seed=random_seed,
                                   time_limit=warnning_time,
                                   warning_limit=num_of_warning,
                                   displayer=displayer,
                                   players_namelist=players_names)
            # print(file_path)
            with HidePrint(options.saveLog, file_path, f_name):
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

            if options.saveGameRecord:
                # f_name = (file_path + "/replay-" + players_names[0] + '-vs-' + players_names[1] +
                #           datetime.now().strftime("%d-%b-%Y-%H-%M-%S-%f") + '.replay')
                if not os.path.exists(file_path):
                    os.makedirs(file_path)
                if not options.superQuiet:
                    print("Game ({}/{}) has been recorded!\n".format(i + 1, options.multipleGames))
                record = pickle.dumps(replay)
                with open(file_path + "/replay-" + f_name + ".reply", 'wb') as f:
                    f.write(record)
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


def loadParameter():
    """
    Processes the command used to run Azul from the command line.
    """
    usageStr = """
    USAGE:      python runner.py <options>
    EXAMPLES:   (1) python runner.py
                    - starts a game with two NaivePlayer
                (2) python runner.py -r naive_player -b myPlayer
                    - starts a fully automated game where the red team is a NaivePlayer and blue team is myPlayer
    """
    parser = OptionParser(usageStr)

    parser.add_option('-r',
                      '--red',
                      help='Red team player file (default: imitation_player)',
                      default='imitation_player')
    parser.add_option('-b', '--blue', help='Blue team player file (default: naive_player)', default='naive_player')
    parser.add_option('--redName', help='Red team name (default: Red NaivePlayer)', default='Red RL Player')
    parser.add_option('--blueName', help='Blue team name (default: Blue NaivePlayer)', default='Blue NaivePlayer')
    parser.add_option('-t',
                      '--textgraphics',
                      action='store_true',
                      help='Display output as text only (default: False)',
                      default=False)
    parser.add_option('-q',
                      '--quiet',
                      action='store_true',
                      help='No text nor graphics output, only show game info',
                      default=False)
    parser.add_option('-Q', '--superQuiet', action='store_true', help='No output at all', default=False)
    parser.add_option('-w',
                      '--warningTimeLimit',
                      type='float',
                      help='Time limit for a warning of one move in seconds (default: 1)',
                      default=1.0)
    parser.add_option('-n',
                      '--numOfWarnings',
                      type='int',
                      help='Num of warnings a team can get before fail (default: 3)',
                      default=3)
    parser.add_option('-m', '--multipleGames', type='int', help='Run multiple games in a row', default=1)
    parser.add_option('--setRandomSeed',
                      type='int',
                      help='Set the random seed, otherwise it will be completely random (default: 90054)',
                      default=90054)
    parser.add_option(
        '-s',
        '--saveGameRecord',
        action='store_true',
        help='Writes game histories to a file (named by teams\' names and the time they were played) (default: False)',
        default=False)
    parser.add_option('-o', '--output', help='output directory for replay and log (default: output)', default='output')
    parser.add_option('-l',
                      '--saveLog',
                      action='store_true',
                      help='Writes player printed information into a log file(named by the time they were played)',
                      default=False)
    parser.add_option('--replay', default=None, help='Replays a recorded game file by a relative path')
    parser.add_option('--delay',
                      type='float',
                      help='Delay action in a play or replay by input (float) seconds (default 0.1)',
                      default=0.1)
    parser.add_option('--saveDecisionData', action='store_true', help='Save decision data for RL player', default=False)

    options, otherjunk = parser.parse_args(sys.argv[1:])
    assert len(otherjunk) == 0, "Unrecognized options: " + str(otherjunk)
    return options


def run_simple(model: keras.Model,
               num_games: int = 1,
               seeds: list[int] | None = None,
               verbose: bool = False,
               show_progress: bool = True,
               progress_desc: str = "Running games") -> tuple[Sink, dict]:
    """
    :return: the Sink object containing recorded data from the DQN player,
             and a dict of KPIs from the games played
    :rtype: tuple[Sink, dict]
    """
    players = [
        RecordingPlayer(DQNPlayer(0, model=model)),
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
    }
    if verbose:
        print(
            "Over {} games: \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nPlayer {} earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nAnd {} games tied."  # noqa
            .format(num_games, gr.players_namelist[0], r_avg, r_win, r_win_rate, gr.players_namelist[1], b_avg, b_win,
                    b_win_rate, tie))
    return players[0].sink, kpis


def _wrapper_run_simple(args):
    """Needed to wrap run_simple for multiprocessing."""
    model_path, num_games, seeds = args

    # Load model from disk in worker process
    model = keras.models.load_model(model_path)

    return run_simple(
        model=model,
        num_games=num_games,
        seeds=seeds,
        verbose=False,
        show_progress=False,
    )


def run_simple_parallel(model: keras.Model,
                        num_games: int = 1,
                        seeds: list[int] | None = None,
                        verbose: bool = False,
                        show_progress: bool = True,
                        progress_desc: str = "Running games",
                        num_processes: int | None = None) -> tuple[Sink, dict]:
    """
    Parallel version of run_simple that distributes games across multiple CPU cores.
    
    :param model: The Keras model to use for the DQN player
    :param num_games: Total number of games to run
    :param verbose: Whether to print summary statistics
    :param show_progress: Whether to show progress bars
    :param progress_desc: Description for the progress bar
    :param num_processes: Number of worker processes (None = CPU count)
    :return: Merged Sink object and aggregated KPIs
    :rtype: tuple[Sink, dict]
    """
    if num_processes is None:
        num_processes = os.cpu_count()

    if seeds is None:
        seeds = [secrets.randbits(64) for _ in range(num_games)]

    # For small numbers of games, just run sequentially
    if num_processes <= 1 or num_games < num_processes:
        return run_simple(model=model,
                          num_games=num_games,
                          seeds=seeds,
                          verbose=verbose,
                          show_progress=show_progress,
                          progress_desc=progress_desc)

    # Save model to temporary file
    with tempfile.NamedTemporaryFile(suffix='.keras', delete=False) as tmp:
        model.save(tmp.name)
        model_path = tmp.name

    # Distribute games across workers
    games_per_worker = num_games // num_processes
    remaining_games = num_games % num_processes

    try:
        # Create worker arguments: (model_bytes, num_games, seed_offset, show_progress)
        worker_args: list[tuple] = []
        remaining_seeds: list[int] = seeds.copy()

        for i in range(num_processes):
            # Distribute remaining games to first workers
            num_worker_games = games_per_worker + (1 if i < remaining_games else 0)
            if num_worker_games > 0:
                worker_args.append((model_path, num_worker_games, remaining_seeds[:num_worker_games]))
                remaining_seeds = remaining_seeds[num_worker_games:]
        # Run workers in parallel
        if show_progress:
            print(f"{progress_desc}: Running {num_games} games on {len(worker_args)} workers...")

        with Pool(processes=len(worker_args)) as pool:
            results = pool.map(_wrapper_run_simple, worker_args)
    finally:
        # Clean up temporary model file
        if os.path.exists(model_path):
            os.unlink(model_path)

    # Merge all sinks and KPIs
    merged_sink = Sink()
    merged_kpis = {
        "red_total_score": 0,
        "blue_total_score": 0,
        "red_avg_score": 0,
        "blue_avg_score": 0,
        "red_win_count": 0,
        "blue_win_count": 0,
        "red_win_rate": 0,
        "blue_win_rate": 0,
        "tie_count": 0,
    }

    for sink, kpis in results:
        # Merge sink data
        merged_sink.game_uuid_list.extend(sink.game_uuid_list)
        merged_sink.s_list.extend(sink.s_list)
        merged_sink.a_list.extend(sink.a_list)
        merged_sink.a_mask_list.extend(sink.a_mask_list)
        merged_sink.R_list.extend(sink.R_list)
        merged_sink.s2_list.extend(sink.s2_list)
        merged_sink.a2_mask_list.extend(sink.a2_mask_list)
        merged_sink.done_list.extend(sink.done_list)

        # Aggregate KPIs (need to convert averages back to totals)
        num_worker_games = kpis["red_win_count"] + kpis["blue_win_count"] + kpis["tie_count"]
        merged_kpis["red_total_score"] += kpis["red_total_score"]
        merged_kpis["blue_total_score"] += kpis["blue_total_score"]
        merged_kpis["red_win_count"] += kpis["red_win_count"]
        merged_kpis["blue_win_count"] += kpis["blue_win_count"]
        merged_kpis["tie_count"] += kpis["tie_count"]

    # Calculate final KPIs
    merged_kpis["red_avg_score"] = merged_kpis["red_total_score"] / num_games
    merged_kpis["blue_avg_score"] = merged_kpis["blue_total_score"] / num_games
    merged_kpis["red_win_rate"] = merged_kpis["red_win_count"] / num_games
    merged_kpis["blue_win_rate"] = merged_kpis["blue_win_count"] / num_games

    if verbose:
        print(
            "Over {} games: \nPlayer red earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nPlayer blue earned {:+.2f} points on average and won {} games, winning rate {:.2f}; \nAnd {} games tied."  # noqa
            .format(num_games, merged_kpis["red_avg_score"], merged_kpis["red_win_count"], merged_kpis["red_win_rate"],
                    merged_kpis["blue_avg_score"], merged_kpis["blue_win_count"], merged_kpis["blue_win_rate"],
                    merged_kpis["tie_count"]))

    return merged_sink, merged_kpis


if __name__ == '__main__':
    """
    The main function called when advance_model.py is run
    from the command line:

    > python runner.py

    See the usage string for more details.

    > python runner.py --help
    """

    options = loadParameter()
    run(options)
