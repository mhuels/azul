# Azul

Azul game engine and reinforcement-learning experiments.

The project exposes a single CLI with three subcommands:

- `azul play`
- `azul train`
- `azul visualize`

## Installation

Requires Python 3.11 or newer.

Create and activate a virtual environment, then install the project:

```bash
python -m venv .venv
. .venv/bin/activate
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
