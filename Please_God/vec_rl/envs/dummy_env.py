# vec_rl/envs/dummy_env.py
from __future__ import annotations

import math
import random
from typing import Any, Dict, Tuple

from .base_env import BaseEnv


class DummyEnv(BaseEnv):
    """
    A toy env for Phase 0.

    State:
        x in R, starts at 0.
    Action:
        a in {-1, 0, 1}, we just expect an int here for now.
    Dynamics:
        x_{t+1} = x_t + a + noise
    Reward:
        -|x_t|  (goal: keep x near 0)
    Episode length: fixed horizon.
    """

    def __init__(self, max_steps: int = 50, noise_std: float = 0.1):
        self.max_steps = max_steps
        self.noise_std = noise_std

        self._step_count = 0
        self._x = 0.0
        self._rng = random.Random()

    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self._step_count = 0
        self._x = 0.0
        return self._build_obs()

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        # Very simple: expect action["scalar"] in {-1, 0, 1}
        a_raw = action.get("scalar", 0)
        try:
            a = int(a_raw)
        except (TypeError, ValueError):
            a = 0

        a = max(-1, min(1, a))  # clip

        noise = self._rng.gauss(0.0, self.noise_std)
        self._x = self._x + a + noise
        self._step_count += 1

        reward = -abs(self._x)
        done = self._step_count >= self.max_steps

        obs = self._build_obs()
        info = {
            "x": self._x,
            "step": self._step_count,
        }
        return obs, float(reward), done, info

    def seed(self, seed: int) -> None:
        self._rng.seed(seed)

    def _build_obs(self) -> Dict[str, Any]:
        # Already use dict structure so later we can drop in real graph obs.
        return {
            "scalar_state": self._x,
            "step": self._step_count,
        }
