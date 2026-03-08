# Imitated supervised learning

* existing (naive) policy pi_naive(s) = a
  * compute replay buffer tuples (s,a)
* train neural network for new policy pi_new(s) = a
* doesn't need any (game) reward

# Deep Q Network (DQN)

* neural network for Q-function Q(s,a)
  * state = s like before
  * action = a like before (one-hot encoded)
* policy pi(s) = argmax_a Q(s,a) [given state s, compute Q(s,a) for all a and take the a for which Q has the largest value]
* use pi(s) = a to compute replay buffer tuples (s,a,R(s,a,s'),s')
  * reward R(s,a,s') needs to be defined
  * new state s' needs to be stored as well
  * ~10k tuples needed
* model training where x=(s,a), y=R(s,a,s')+max_a' Q(s',a')

### Rewards

* need to be per decision -> working toward final bonuses might need to be incentivized early
  * grab count (over all players) and round number needed as features -> done
  * **game_finished needed as feature**
* after each grab:
  * reward for each tile going to a pattern line -> done
  * penalty for each tile going to the floor line -> done
  * reward for finishing a pattern line (+1) -> done
  * reward for working towards a pattern line which will lead to a bonus -> done
    * at round end: expected bonus points for row neighbours (nrow+ncol-1) -> done
    * at game end: row (+2), column (+7) and set boni (+10) [each multiplied with finished/total] -> done
  * ~~reward for taking the 1st player token (counteract the -1 score a little)~~
* ~~after each round:~~
  * ~~actual game_state.score difference between before and after the round (includes floor tile penalties)~~
  * ~~penalize unfinished lines at round end?~~
* ~~after the game:~~
  * ~~row, column and set boni (use game_state.score)~~

### Next steps:

* [X] add essential state features (all except opponent)
* [X] implement minimal reward function R(s,a,s') -> s' not needed
* [X] adjust runner:run() to be usable in training loop
* [X] implement DQN (Deep Q Network) training steps
  * [X] play (generate training data with Q)
  * [X] train (train Q_new with training data)

## Sources: Andrew Ng (Coursera Course 3 Week 3)
