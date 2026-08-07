"""
Random seed utility.

Ensures reproducibility across
different ML libraries.
"""


import random
import numpy as np
import tensorflow as tf
import torch
from src.constants.constants import DEFAULT_RANDOM_SEED



def set_seed(
    seed=DEFAULT_RANDOM_SEED
):
    """
    Set random seed for reproducibility.

    Controls randomness in:
    - Python random module
    - NumPy
    - TensorFlow (if available)
    - PyTorch (if available)

    Parameters
    ----------
    seed : int
        Random seed value.
    """
    # Python randomness
    random.seed(
        seed
    )

    # NumPy randomness
    np.random.seed(
        seed
    )

    # TensorFlow
    try:

        tf.random.set_seed(
            seed
        )
    except ImportError:
        pass

    # PyTorch
    try:
        torch.manual_seed(
            seed
        )

        torch.cuda.manual_seed_all(
            seed
        )
    except ImportError:
        pass