# vec_rl/utils/seeding.py
from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np


def set_global_seed(seed: Optional[int] = None) -> int:
    """
    Set random seeds for Python and numpy.

    Returns the seed actually used.
    """
    if seed is None:
        # Derive a seed from OS randomness
        seed = int.from_bytes(os.urandom(4), "big")

    random.seed(seed)
    np.random.seed(seed)

    return seed
