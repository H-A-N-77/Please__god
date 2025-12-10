# vec_rl/agents/random_agent.py
from __future__ import annotations

import random
from typing import Any, Dict

from .base_agent import BaseAgent


class RandomScalarAgent(BaseAgent):
    """
    For DummyEnv:
        action["scalar"] in {-1, 0, 1}.
    """

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        a = self._rng.choice([-1, 0, 1])
        return {"scalar": a}
