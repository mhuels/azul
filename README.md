# Collect (imitation) training data

```bash
python -m runner -q --saveDecisionData --delay 0 -m 4000
```

4000 games correspond to roughly 100k decisions

# Train model via imitation

```bash
python -m players.train_imitation_model decision_data-NaivePlayer-20260103-151655-584937.h5 --epochs=100
```