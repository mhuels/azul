# Goal:

make project presentable

# Main Steps:
1. clean up code (remove unnecessary stuff, restructure CLI)
2. add basic tests
3. integrate interactive player (to be able to play against a model)
4. polish README (how-tos, purpose of the project, roadmap)

# Tasks

* [ ] clean up code (replays, logging, random_player, imitation_player)
* [ ] implement clean command line interface (CLI) + package entrypoint
* [ ] add end to end tests for each CLI subcommand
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

