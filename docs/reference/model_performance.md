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

play time goes down significantly; overhead at higher number of cores as expected; still worth using as many cores as possible up to `num_games_per_round`

## training round convergence

![Training round convergence](images/dqn_nrounds=6000_converged.png)

* converged after ~4000 training rounds
* at ~3000 training rounds, the policy became unstable (large loss) and stabilized again, but with worse performance
* reward functions seems to be unaligned with actual game score -> the performance dropped after ~3000 training rounds
* playstyle inspection: policy never fills the first row, instead focusses on second and third row as well as set bonus (e.g. 5 yellows) -> should be a problem with the reward function (see point above)

* [X] improvement idea: the training process should keep a copy of the model with the best performance as well for retrospection (and as later starting point)

![Vertical player](images/dqn_nrounds=6000_vertical_player.png)

* peak after ~400 training rounds -> afterwards getting worse again
* try different reward functions and then epsilon-greedy learning
* interesting observation: this run's policy tries to complete the first column and first two rows
  * both the best model (after ~400 rounds) as well as the final model (after 6000 rounds), but the best one was doing it better

## fixing the reward function

* added epsilon-greedy method -> slight improvement (will investigate impact later)
* added another hidden layer (now 128x128x128) to the neural net to allow for more precise Q predictions (will investigate impact later)
* added two new metrics
  * average sum of rewards (return) per round -> actual measured return per played game
  * average Q-value (predicted return) per round -> predicted return over the span of a played game
* during the training, these both increase over time; predicted return lags behind; as the predicted return improves, the policy improves, which let's the measured return improve; convergence after around 40k training rounds, but still slowly increasing
* average measured return is currently higher than average score -> sign of a bug within the reward function
  * this became a lot more apparent for a run without prepayment (already getting scores while filling a line instead of only at the end)
  * fixed one bug which led to the model always prioritizing the rightmost column -> fixing it led to an score increase from 31 -> 47
  * fixed another bug in the reward function which rewarded "bad" moves (like putting stones to the floor line) when the tile color matched a line which was already full -> fixing it led to another score increase from 47 -> 55
  * now, the average measured return is slightly lower than the average score
  * the return could be identical to the score with two more adjustments
    1. account for already finished lines when estimating the reward for placing a tile -> return is too low because this is missing
    2. remove prepayment -> return is currently too high because some prepayed rewards are not fulfilled later by actual scoring; prepayment should not be necessary for DQN, because Bellman's equation allows DQN to "learn" future rewards; however, training might be slower without prepayment
* convergence is slower now -> increased training rounds from 6k to 42k
* playstyle inspection (after both bugfixes):
  * prioritizes column 2 and rows 1+2, then column 1 -> then row 3
  * no set bonusses yet
  * first round uses diagonal placement + connects them in next round (total of 6 points for 3 tiles) -> better than vertical placement + horizontal in next round (total of 5 points for 3 tiles)

<table>
<tr>
<td>

**Before bugfix without prepayment**

![Before bugfix without prepayment](images/dqn_rounds=42000_no_prepayment.png)

</td>
<td>

**After bugfix with 50% prepayment**

![After bugfix with 50% prepayment](images/dqn_rounds=42000_bug_fixed.png)

</td>
<td>

**After second bugfix with 50% prepayment**

![After second bugfix with 50% prepayment](images/dqn_rounds=42000_bug_fixed2.png)

</td>
</tr>
</table>

### Removing prepayment

* use real scores of the game engine as reward 
* boosts average score from 55 -> 62 (40k training rounds -> score = 58, 50k+ training rounds -> score = 62)

![Real game scores](images/dqn_rounds=40k_delayed_rewards.png)

* play style inspection:
  * prioritizes middle column and row 1+2 then builds row 3 from middle outward (for small points)
  * very rarely goes for white set bonus
* highest average score in a competitive [tournament](https://github.com/mgsweet/Azul-MCTS-AI/tree/master) was 57 -> our score should be good enough for now
* next steps/goals:
  * [ ] add more features to game state embedding (information about opponent)
  * [ ] optional: add a reward for winning the game
  * [ ] allow playing against itself
