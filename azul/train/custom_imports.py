# SPDX-License-Identifier: GPL-3.0-or-later

"""
Custom imports module for TensorFlow/Keras with warning suppression.
This module must be imported before any TensorFlow/Keras code to properly
set environment variables and filter warnings.
"""
import os
import warnings

# Set TensorFlow logging level before importing
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'  # 0=all, 1=no INFO, 2=no INFO+WARNING, 3=no INFO+WARNING+ERROR

# Filter specific Keras FutureWarning about np.object
warnings.filterwarnings('ignore',
                        category=FutureWarning,
                        module='keras',
                        message='.*np\\.object.*will be defined as the corresponding NumPy scalar')

# Now import TensorFlow and Keras
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

__all__ = ['keras', 'tf']  # for wildcard imports
