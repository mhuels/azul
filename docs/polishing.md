# Goal:

make project presentable

# Main Steps:

1. clean up code (remove unnecessary stuff, restructure CLI)
2. add basic tests
3. integrate interactive player (to be able to play against a model)
4. polish README (how-tos, purpose of the project, roadmap)

# Tasks

* [X] clean up uncritical code (replays, logging, random_player, imitation_player)
  * [X] Delete random_player.py
  * [X] Delete imitation_player.py
  * [X] Delete train_imitation_model.py
  * [X] Remove replay/logging/save-record code and options from runner.py
  * [X] Remove optparse CLI from runner.py (replace with new CLI later)
  * [X] Remove commented-out code in runner.py
  * [X] Replace README.md entirely
* [X] simplify runner.py
  * [X] simplify run() by removing unnecessary parameters
  * [X] merge run_simple() into run()
* [X] refactor code structure (see below under Architecture)
* [X] implement clean command line interface (CLI) + package entrypoint
  * [X] Add pyproject.toml with console script azul
  * [X] Add cli.py with argparse + subcommands skeleton
  * [X] Implement train by delegating to azul.train.train.main(...)
  * [X] Implement visualize by delegating to azul.train.visualize.visualize_training_run(...)
  * [X] Implement play using by delegating to azul.play.run(...)
  * [X] Add CLI smoke tests for azul play/train/visualize --help and basic paths
* [X] add end to end tests for each CLI subcommand
* [X] clean up critical code (game engine related code)
  * [X] Remove ReplayRunner from advance_model.py after CLI no longer references it
  * [X] Replace mutable default argument in AdvanceGameRunner constructor (`players_namelist`)
  * [X] Replace runtime `assert` checks with explicit exceptions in engine runners
  * [X] Remove broad `except AttributeError` around `StartRound` calls
  * [X] Rename `_EndGame` parameter `id` to `player_id`
  * [X] Remove unused legacy `GameRunner` from engine/model.py
* [X] integrate interactive player (accept actions via command line)
* [X] overhaul `azul train` parameters (add missing ones)
* [X] check in currently best performing model (choose as default for --p2)
* [X] update licensing information
  * [X] is LICENSE still up-to-date? -> yes
  * [X] document modifications in licensing headers from Michelle Blom's files (https://github.com/michelleblom/AZUL)
    * [X] engine/model.py -> model.py
    * [X] players/naive_player.py -> naive_player.py
    * [X] engine/utils.py -> utils.py
  * [X] add licensing headers including modifications in files from Guang Hu and Ruihan Zhang (https://github.com/guanghuhappysf128/AZUL)
    * [X] engine/advance_model.py -> advance_model.py
    * [X] ui/utils.py -> display_utils.py
    * [X] players/interactive_player.py -> iplayer.py
    * [X] play.py -> runner.py
  * [X] add licensing headers including modifications in files from Aaron Yau, Alan Ung and Aoqi Zuo (https://github.com/mgsweet/Azul-MCTS-AI)
    * [X] resources/ -> resources/
    * [X] displayer.py -> ui/displayer.py
  * [X] optional: add licensing information in relevant files that I wrote
* [X] clean up docs/ folder
* [X] add how-tos to README
* [X] create narrative for README (purpose, story via docs/model_performance)
* [ ] add roadmap to README

# Definitions

## Command line interface (CLI)

* main entry point `azul`
* subcommands `play`, `train`, `visualize`

### azul play

* functionality of current runner.py
* change to argparse.ArgumentParser
* remove unnecessary options (e.g. replay-related)
* `--p1 interactive` (default: interactive)
* `--p2 dqn` (default: dqn:latest)
* accepts model_path, but also aliases

### azul train

* just DQN training
* parameters via command line arguments (`--training_rounds 1000`)
* tunable training parameters:

| adjustment frequency  | current parameter name                 | new parameter name             | CLI parameter name               |
| --------------------- | -------------------------------------- | ------------------------------ | -------------------------------- |
| very likely           | `num_training_rounds`                | `num_training_rounds`        | `--training-rounds`            |
| very likely           | `learning_rate`                      | `learning_rate`              | `--learning-rate`              |
| very likely           | `batch_size`                         | `replay_batch_size`          | `--replay-batch-size`          |
| very likely           | `epsilon`                            | `exploration_epsilon`        | `--exploration-epsilon`        |
| likely                | `n_epochs_per_round`                 | `num_epochs_per_round`       | `--epochs-per-round`           |
| likely                | `num_games_per_round`                | `num_games_per_round`        | `--games-per-round`            |
| likely                | `buffer_size`                        | `replay_buffer_size`         | `--replay-buffer-size`         |
| likely                | `soft_update_factor`                 | `gradient_scale`             | `--gradient-scale`             |
| sometimes             | `reward_method`                      | `reward_timing`              | `--reward-timing`              |
| sometimes             | `update_target_model_every_n_rounds` | `target_model_sync_interval` | `--target-model-sync-interval` |
| sometimes             | `num_warmup_games`                   | `num_warmup_games`           | `--warmup-games`               |
| occasional / unlikely | `init_model`                         | `init_model`                 | `--init-model`                 |
| occasional / unlikely | `num_validation_games`               | `num_validation_games`       | `--validation-games`           |

### azul visualize

* visualize training results from metadata
* use latest training by default

## Architecture

```
azul/
  __init__.py
  cli.py
  config.py
  play.py

  # Core game engine
  engine/
    __init__.py
    model.py
    advance_model.py
    utils.py

  # Presentation/UI layer
  ui/
    __init__.py
    displayer.py
    display_utils.py

  # Runtime player implementations only
  players/
    __init__.py
    iplayer.py
    naive_player.py
    dqn_player.py
    recording_player.py

  # Training pipeline and tooling
  train/
    __init__.py
    train.py
    rl_utils.py
    parallel_play.py
    utils.py
    visualize.py
    custom_imports.py
```

### Tests

Unit tests are colocated; integration/E2E tests stay in top-level tests/.

Example:

```
azul/
  cli.py
  train/
    rl_utils.py
    tests/
      test_rl_utils.py  # unit tests
tests/
  test_cli.py  # E2E tests
```
