# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from upstream Azul projects in chronological order:
# 1) Michelle Blom's AZUL repository.
# 2) Guang Hu and Ruihan Zhang's AZUL fork.
# Original upstream path in Guang Hu/Zhang fork: advance_model.py.
# Modified in this repository by Marcel Hülsberg, 2026.
# Summary of local modifications:
# - Migrated imports to package-local modules and added explicit typing.
# - Replaced assert/broad-except control flow with explicit validation and timeout handling.
# - Removed legacy replay runner and added score-change tracking hook for recording players.
"""Advanced game runner and player abstractions."""

from contextlib import contextmanager
import copy
import random

from func_timeout import FunctionTimedOut, func_timeout

from azul.engine.model import GameState, Move, Player
from azul.engine.utils import ValidMove


class AdvancePlayer(Player):

    def __init__(self, _id):
        super().__init__(_id)

    def StartRound(self, game_state: GameState):
        return None

    def SelectMove(self, moves: list[Move], game_state: GameState) -> Move:
        return random.choice(moves)


class AdvanceGameRunner:

    def __init__(self,
                 player_list: list[AdvancePlayer],
                 seed=1,
                 time_limit=1,
                 startRound_time_limit=1,
                 warning_limit=3,
                 displayer=None,
                 players_namelist: list[str] | None = None):

        self.seed = seed
        random.seed(self.seed)
        self.seed_list = [random.randint(0, 10**10) for _ in range(1000)]
        self.seed_idx = 0

        # Make sure we are forming a valid game, and that player
        # id's range from 0 to N-1, where N is the number of players.
        if len(player_list) > 4:
            raise ValueError("At most 4 players are supported")
        if len(player_list) <= 1:
            raise ValueError("At least 2 players are required")

        i = 0
        for plyr in player_list:
            if plyr.id != i:
                raise ValueError(f"Expected player id {i}, got {plyr.id}")
            i += 1

        self.game_state = GameState(len(player_list))
        self.players = player_list
        if players_namelist is None:
            players_namelist = ["Alice", "Bob"]
        self.players_namelist = players_namelist

        self.time_limit = time_limit
        self.startRound_time_limit = startRound_time_limit
        self.warning_limit = warning_limit
        self.warnings = [0] * len(player_list)
        self.warning_positions = []

        self.displayer = displayer

        if self.displayer is not None:
            self.displayer.InitDisplayer(self)

    def _EndGame(self, player_order, isTimeOut=True, player_id=None):
        player_traces = {
            "seed": self.seed,
            "player_num": len(player_order),
            "players_namelist": self.players_namelist,
            "warning_positions": self.warning_positions,
            "warning_limit": self.warning_limit
        }

        if isTimeOut:
            player_traces.update({
                pid: [0, plr_state.player_trace]
                for pid, plr_state in enumerate(self.game_state.players)
            })
            player_traces[player_id][0] = -1
            self.game_state.players[player_id].score = -1
        else:
            for i in player_order:
                plr_state = self.game_state.players[i]
                plr_state.EndOfGameScore()
                player_traces[i] = (plr_state.score, plr_state.player_trace)

        if self.displayer is not None:
            self.displayer.EndGame(self.game_state)

        return player_traces

    def Run(self):
        player_order = []
        for i in range(self.game_state.first_player, len(self.players)):
            player_order.append(i)

        for i in range(0, self.game_state.first_player):
            player_order.append(i)

        game_continuing = True
        round_count = 0
        move_count = 0

        for plr in self.game_state.players:
            plr.player_trace.StartRound()

        for i in player_order:
            gs_copy = copy.deepcopy(self.game_state)
            start_round = getattr(self.players[i], "StartRound", None)
            if start_round is None:
                continue
            try:
                func_timeout(self.startRound_time_limit, start_round, args=(gs_copy, ))
            except FunctionTimedOut:
                self.warnings[i] += 1
                if self.displayer is not None:
                    self.displayer.TimeOutWarning(self, i)
                self.warning_positions.append((i, round_count, -1))

                if self.warnings[i] == self.warning_limit:
                    player_traces = self._EndGame(player_order, isTimeOut=True, player_id=i)
                    return player_traces

        random.seed(self.seed_list[self.seed_idx])
        self.seed_idx += 1

        if self.displayer is not None:
            self.displayer.StartRound(self.game_state)

        while game_continuing:
            for i in player_order:
                plr_state = self.game_state.players[i]
                moves = plr_state.GetAvailableMoves(self.game_state)

                gs_copy = copy.deepcopy(self.game_state)
                moves_copy = copy.deepcopy(moves)

                try:
                    if self.time_limit is None:
                        selected = self.players[i].SelectMove(moves_copy, gs_copy)
                    else:
                        selected = func_timeout(self.time_limit, self.players[i].SelectMove, args=(moves_copy, gs_copy))

                except FunctionTimedOut:
                    self.warnings[i] += 1
                    if self.displayer is not None:
                        self.displayer.TimeOutWarning(self, i)
                    self.warning_positions.append((i, round_count, move_count))

                    if self.warnings[i] == self.warning_limit:
                        player_traces = self._EndGame(player_order, isTimeOut=True, player_id=i)
                        return player_traces

                    selected = random.choice(moves)

                if not ValidMove(selected, moves):
                    raise ValueError(f"Invalid move selected by player {i}: {selected}")
                random.seed(self.seed_list[self.seed_idx])
                self.seed_idx += 1
                self.game_state.ExecuteMove(i, selected)

                if self.displayer is not None:
                    self.displayer.ExcuteMove(i, selected, self.game_state)

                if not self.game_state.TilesRemaining():
                    break

            # Have we reached the end of round?
            if self.game_state.TilesRemaining():
                move_count += 1
                continue

            # It is the end of round
            with self._track_score_changes(player_order):
                self.game_state.ExecuteEndOfRound()

            if self.displayer is not None:
                self.displayer.EndRound(self.game_state)

            # Is it the end of the game?
            for i in player_order:
                plr_state = self.game_state.players[i]
                completed_rows = plr_state.GetCompletedRows()

                if completed_rows > 0:
                    game_continuing = False
                    break

            # Set up the next round
            if game_continuing:
                round_count += 1
                move_count = 0
                self.game_state.SetupNewRound()
                player_order = []
                for i in range(self.game_state.first_player, len(self.players)):
                    player_order.append(i)

                for i in range(0, self.game_state.first_player):
                    player_order.append(i)

                for i in player_order:
                    gs_copy = copy.deepcopy(self.game_state)
                    start_round = getattr(self.players[i], "StartRound", None)
                    if start_round is None:
                        continue
                    try:
                        func_timeout(self.startRound_time_limit, start_round, args=(gs_copy, ))
                    except FunctionTimedOut:
                        self.warnings[i] += 1
                        if self.displayer is not None:
                            self.displayer.TimeOutWarning(self, i)
                        self.warning_positions.append((i, round_count, -1))

                        if self.warnings[i] == self.warning_limit:
                            player_traces = self._EndGame(player_order, isTimeOut=True, player_id=i)
                            return player_traces

                random.seed(self.seed_list[self.seed_idx])
                self.seed_idx += 1

                if self.displayer is not None:
                    self.displayer.StartRound(self.game_state)

        # Score player bonuses
        with self._track_score_changes(player_order):
            player_traces = self._EndGame(player_order, isTimeOut=False)

        # Return scores
        return player_traces

    @contextmanager
    def _track_score_changes(self, player_order: list[int]):
        """Context manager to track and update score changes for recording players."""
        prev_scores = [plr.score for plr in self.game_state.players]
        yield
        # After the yield, update recording players with actual score changes
        for i in player_order:
            player = self.players[i]
            if hasattr(player, 'accumulate_last_reward'):
                score_change = self.game_state.players[i].score - prev_scores[i]
                player.accumulate_last_reward(score_change)
