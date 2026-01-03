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
* use pi(s) = a to compute replay buffer tuples (s,a,R(s),s')
  * reward R(s) needs to be defined
  * new state s' needs to be stored as well
  * ~10k tuples needed
* model training where x=(s,a), y=R(s)+max_a' Q(s',a')

## Sources: Andrew Ng (Coursera Course 3 Week 3)
