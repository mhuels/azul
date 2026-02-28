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
* [ ] implement clean command line interface (CLI) + package entrypoint
  * [ ] Add pyproject.toml with console script azul
  * [ ] Add cli.py with argparse + subcommands skeleton
  * [ ] Implement train by delegating to players.train_dqn_model.main(...)
  * [ ] Implement visualize by delegating to players.visualize.visualize_training_run(...)
  * [ ] Implement play using a cleaned wrapper around current runner.run(...) logic
  * [ ] Add CLI smoke tests for azul play/train/visualize --help and basic paths
* [ ] add end to end tests for each CLI subcommand
* [ ] clean up critical code (game engine related code)
  * [ ] Remove ReplayRunner from advance_model.py after CLI no longer references it
* [ ] integrate interactive player (accept actions via command line)
* [ ] add how-tos to README
* [ ] create narrative for README (purpose, story via docs/model_performance)
* [ ] add roadmap to README

# Definitions

## Command line interface (CLI)

* main entry point `azul`
* subcommands `play`, `train`, `visualize`

### azul play

* functionality of current runner.py
* change to argparse.ArgumentParser
* remove unnecessary options (e.g. replay-related)
* `--red player_red` (default: interactive)
* `--blue player_blue` (default: dqn:latest)
* accepts model_path, but also aliases

### azul train

* just DQN training
* parameters via command line arguments or environment variables (`--num_training_rounds 1000` vs. `NUM_TRAINING_ROUNDS=1000`)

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
