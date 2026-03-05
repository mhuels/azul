# Azul

Azul game engine and reinforcement-learning experiments.

This repository is currently being polished. The immediate focus is a cleaner public interface for:

- playing games (`play`)
- training a DQN agent (`train`)
- visualizing training runs (`visualize`)

## Current Status

- Core game engine and DQN training code are present.
- Legacy scripts and interfaces are being removed/refactored.
- A unified `azul` CLI and improved documentation are planned next.

## Testing

Run all tests:

```bash
pytest
```

Run non-slow tests only:

```bash
pytest -m "not slow"
```

More complete usage documentation and project narrative will be added as part of the polishing roadmap in `docs/polishing.md`.

## Model Progression

| model version | average score | average winrate | improvement compared to the previous version |
| --- | ---: | ---: | --- |
| `dqn:v1` | 33.90 | 0.60 | Early interactive DQN baseline (play/train rounds with replay + target updates). |
| `dqn:v2` | 37.80 | 0.59 | Added epsilon-greedy exploration to improve policy search beyond deterministic behavior. |
| `dqn:v3` | 47.09 | 0.73 | Fixed reward bug that biased the policy toward the rightmost column. |
| `dqn:v4` | 55.23 | 0.82 | Fixed reward bug that rewarded bad floor-line placements on already-full colors. |
| `dqn:v5` | 58.71 | 0.92 | Switched to delayed rewards from real game score (instead of prepayment-style shaping). |
