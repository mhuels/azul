# Imitation learning

* learning from NaivePlayer
* 100 epochs are usually enough
* two layers with 16, 32, 64 and 128 units each
  * performance both in sparse_categorical_accuracy and actual playing performance (`python -m runner -q -m 100`) improved with unit size
  * e.g. 128x128 units resulted in 31/100 games won (best possible being 50/100)
  * sparse_categorical_accuracy of validation set doesn't increase from 64 -> 128 (sign of overfitting), however sparse_categorical_accuracy might be improper metric since it doesn't account for move masking
* 2-4 layers with 16, 32, 64 and 128 units each
  * actual playing performance didn't get better than with 128x128, but 64x64x64x64 also works
  * total number of weights seems to be important
  * same overfitting behaviour as with two layers

# DQN learning

* playing against NaivePlayer
* good reward function (immediate rewards after each step)
* 128x128 units in model
* dumb brute-force approach: play 4000 games (~100k decisions) -> then train 10/100/1000 epochs on that data

  * good results already after 10 epochs, better after 100, worse after 1000 due to overfitting
* next steps:

  * [X] interactive learning (alternating play/train/play/train ...)
  * [X] minibatch learning (using full batch right now)
  * [X] soft-update (Q = 0.01 Q_new + 0.99 Q)

## interactive training

* up to 1000 training rounds, 10 games + 10 training epochs per round
* gets to a score of 34 points on average and a winrate of 0.6
* agent has learned to fill the first and second row consistently, but always in the same pattern
* training now takes a while (20 minutes) -> might need to optimize code soon
* next steps/ideas:

  * [X] implement a visualization script to track the learning curve (x=training rounds, y=avg score) -> to check if model has converged and enables hyperparameter optimization
  * [ ] epsilon-greedy learning (exploration/random actions 5% of the time) -> see if the scores get better
  * [ ] try to reduce the state space by exploiting the (color) symmetry
  * [ ] simplify reward function (just the real, no artificial scores) -> see if this leads to higher scores
  * [ ] include opponent information in state embedding (learn to anticipate opponent moves) -> should lead to higher scores and higher winrates
  * [ ] optimization ideas:
    * [X] parallelize play steps (on CPU)
    * [ ] parallelize model training on GPU

## play-parallelization

<table>
<tr>
<td>

| cores | play time [s] | total time [s] |
| ----- | ------------- | -------------- |
| 1     | 127.1         | 185.4          |
| 2     | 63.0          | 106.0          |
| 3     | 50.1          | 89.9           |
| 4     | 38.6          | 75.8           |
| 5     | 30.5          | 66.9           |
| 8     | 29.1          | 64.2           |
| 10    | 19.1          | 53.9           |

</td>
<td>

![Parallel Speedup](parallel_speedup.png)

</td>
</tr>
</table>

play time goes down significantly; overhead at higher number of cores as expected; still worth using as many cores as possible up to `num_games_per_round`

## training round convergence

![Training round convergence](dqn_nrounds=6000_converged.png)

* converged after ~4000 training rounds
* at ~3000 training rounds, the policy became unstable (large loss) and stabilized again, but with worse performance
* reward functions seems to be unaligned with actual game score -> the performance dropped after ~3000 training rounds
* playstyle inspection: policy never fills the first row, instead focusses on second and third row as well as set bonus (e.g. 5 yellows) -> should be a problem with the reward function (see point above)
* improvement idea: the training process should keep a copy of the model with the best performance as well for retrospection (and as later starting point)
