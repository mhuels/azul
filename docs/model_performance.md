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
