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
