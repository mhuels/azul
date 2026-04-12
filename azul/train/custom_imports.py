# SPDX-License-Identifier: GPL-3.0-or-later
"""
Custom imports module for TensorFlow/Keras with warning suppression.
This module must be imported before any TensorFlow/Keras code to properly
set environment variables and filter warnings.
"""
import os
import logging
import warnings


class _TensorFlowGpuWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith("TensorFlow GPU support is not available on native Windows")


# Set TensorFlow logging level before importing
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')  # 0=all, 1=no INFO, 2=no INFO+WARNING, 3=no INFO+WARNING+ERROR
# Disable oneDNN by default to suppress its startup notice
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
# Suppress known non-actionable native-Windows GPU warning without hiding other TensorFlow warnings.
logging.getLogger('tensorflow').addFilter(_TensorFlowGpuWarningFilter())

# Filter specific Keras FutureWarning about np.object
warnings.filterwarnings('ignore',
                        category=FutureWarning,
                        module='keras',
                        message='.*np\\.object.*will be defined as the corresponding NumPy scalar')

# Now import TensorFlow and Keras
import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

__all__ = ['keras', 'tf']  # for wildcard imports
