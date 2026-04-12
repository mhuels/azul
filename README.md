# Azul

Azul game engine and reinforcement-learning experiments.
The board game itself was developed by Michael Kiesling and released by Plan B Games ([Azul on Wikipedia](https://en.wikipedia.org/wiki/Azul_(board_game))).

I started this project to apply reinforcement learning to a board game I genuinely like.
The initial base came from [Azul-MCTS-AI by Yau et al.](https://github.com/mgsweet/Azul-MCTS-AI), including earlier forks by [Guang Hu and Ruihan Zhang](https://github.com/guanghuhappysf128/AZUL) and [Michelle Blom](https://github.com/michelleblom/AZUL).
From there, I iterated on the codebase to run my own experiments, fix issues, and improve training behavior.

As model quality improved, the focus expanded from experimentation to usability: a clean command-line interface for training new models, visualizing training progress, and playing games against different policies.

The project now exposes a single CLI with three subcommands:

- `azul play`
- `azul train`
- `azul visualize`

## About This Project

The training pipeline went through several iterations, including interactive training loops, reward-function bug fixes, and a shift to delayed rewards based on real game score.
Those changes improved policy quality substantially and produced the current best checkpoint (`dqn:v5` in the [table below](#model-progression)).

For deeper experiment notes and plots, see [docs/reference/model_performance.md](docs/reference/model_performance.md).

## DQN Approach (At a Glance)

A DQN (Deep Q-Network) is used as the learning-based policy model in this project.

- Learn a Q-function `Q(s, a)` with a neural network and choose actions via `argmax_a Q(s, a)`.
- Generate replay tuples `(s, a, r, s')` from games against a baseline policy (currently `naive`) and train with Bellman-style targets.
- Emit a reward signal for every decision; in the delayed-reward setup, many intermediate signals are `0` and non-zero rewards come when real game scoring events occur.
- Iterate play/train rounds, then validate by average score and win rate against baseline opponents.

Early design notes and reward-design history are documented in [docs/reference/DQN.md](docs/reference/DQN.md).

## AI-Assisted Development

This project was developed with AI assistance.
Early iterations used GitHub Copilot, and later work used Codex CLI.

The repository includes `AGENTS.md`, which documents collaboration instructions for agent-assisted edits in this codebase.
Final technical decisions, reviews, and acceptance remained with the project maintainer.

## Installation

Requires Python 3.11 or newer.

Create and activate a virtual environment, then install the project:

```bash
python -m venv .venv
. .venv/bin/activate  # Bash (Linux, Unix)
# .venv/Scripts/Activate.ps1  # Powershell (Windows)
pip install -e .
```

## Quick Start

Show CLI help:

```bash
azul --help
```

Verify subcommand wiring:

```bash
azul play --help
```

Run one quick non-interactive game:

```bash
azul play --p1 dqn --p2 naive --displayer none
```

Run a small smoke training run:

```bash
azul train --debug
```

Visualize the latest training run:

```bash
azul visualize
```

Training artifacts are stored in `models/` by default (or in `AZUL_MODELS_DIR` if set; see [Configuration](#configuration)).

Let the freshly trained model play against another policy (dqn:dev defaults to the newest model):

```bash
azul play --p1 dqn:dev --p2 dqn
```

## How-To: Play

Play one game (interactive vs latest DQN model):

```bash
azul play
```

Let a DQN model play against another one (e.g. a naive one):

```bash
azul play --p1 dqn --p2 naive
```

Run multiple games without GUI (useful for model vs model scenarios):

```bash
azul play --p1 dqn --p2 naive --num-games 20 --displayer none
```

Play with an explicit model file:

```bash
azul play --p1 interactive --p2 dqn:models/my_model.keras
```

## How-To: Train

Run training with defaults:

```bash
azul train
```

Run a shorter debug-style training setup (to see if your setup works):

```bash
azul train --debug
```

Continue training from an existing model:

```bash
azul train --init-model models/DQN_128x128_nrounds=500_20260112-183112.keras
```

Validate config without starting model initialization:

```bash
azul train --dry
```

## How-To: Visualize

Visualize the latest training history JSON from `AZUL_MODELS_DIR` (default: `models/`):

```bash
azul visualize
```

Visualize a specific run:

```bash
azul visualize models/DQN_128x128_nrounds=500_20260112-183112.json
```

## Configuration

### Environment Variables

- `AZUL_MODELS_DIR`: Directory used to read and write model/training artifacts.
  - default: `models/`
  - used by: `azul train`, `azul visualize`, and model alias resolution in `azul play` (right now only `dqn:dev`)

Example:

```bash
export AZUL_MODELS_DIR=/path/to/azul-models
azul train --debug
```

## Roadmap

### Near-Term

- Extend the game state representations (embeddings) to include opponent-aware features.
- Compare reward variants (for example optional win bonus) against the delayed-score baseline.
- Extend azul train to support configurable training opponents beyond naive (for example DQN checkpoints and mixed-opponent schedules).

### Stretch Goals

- Add optional self-play training modes and compare them against naive-opponent training.
- Add an optional move-evaluation assist mode for interactive players, showing live value estimates for currently legal actions.
- Add optional GPU-backed DQN training and benchmark it against the current CPU setup.

## Testing

Run all tests:

```bash
pytest
```

Run non-slow tests only:

```bash
pytest -m "not slow"
```

## Model Progression

| model version | average score | average winrate | improvement compared to the previous version |
| --- | ---: | ---: | --- |
| `dqn:v1` | 33.90 | 0.60 | Early interactive DQN baseline (play/train rounds with replay + target updates). |
| `dqn:v2` | 37.80 | 0.59 | Added epsilon-greedy exploration to improve policy search beyond deterministic behavior. |
| `dqn:v3` | 47.09 | 0.73 | Fixed reward bug that biased the policy toward the rightmost column. |
| `dqn:v4` | 55.23 | 0.82 | Fixed reward bug that rewarded bad floor-line placements on already-full colors. |
| `dqn:v5` | 58.71 | 0.92 | Switched to delayed rewards from real game score (instead of prepayment-style shaping). |
