# Azul

Azul game engine and reinforcement-learning experiments.

The project exposes a single CLI with three subcommands:

- `azul play`
- `azul train`
- `azul visualize`

## Quick Start

Install in editable mode:

```bash
pip install -e .
```

Show CLI help:

```bash
azul --help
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

Run a shorter debug-style training setup:

```bash
azul train --training-rounds 100 --games-per-round 8 --epochs-per-round 5 --debug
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

Save plot to PNG:

```bash
azul visualize models/DQN_128x128_nrounds=500_20260112-183112.json --save --output-png models/run500.png
```

## Testing

Run all tests:

```bash
pytest -q
```

Run non-slow tests only:

```bash
pytest -q -m "not slow"
```

## Model Progression

| model version | average score | average winrate | improvement compared to the previous version |
| --- | ---: | ---: | --- |
| `dqn:v1` | 33.90 | 0.60 | Early interactive DQN baseline (play/train rounds with replay + target updates). |
| `dqn:v2` | 37.80 | 0.59 | Added epsilon-greedy exploration to improve policy search beyond deterministic behavior. |
| `dqn:v3` | 47.09 | 0.73 | Fixed reward bug that biased the policy toward the rightmost column. |
| `dqn:v4` | 55.23 | 0.82 | Fixed reward bug that rewarded bad floor-line placements on already-full colors. |
| `dqn:v5` | 58.71 | 0.92 | Switched to delayed rewards from real game score (instead of prepayment-style shaping). |
