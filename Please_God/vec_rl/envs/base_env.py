# vec_rl/envs/base_env.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple


class BaseEnv(ABC):
    """
    Minimal env interface for the VEC project.

    Phase 0: keep it simple, but already enforce the dict obs structure
    we will use later (e.g. obs["rsu"], obs["flow"], obs["global"]).
    """

    @abstractmethod
    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        """Reset env and return initial observation."""
        raise NotImplementedError

    @abstractmethod
    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        One env step.

        Returns:
            obs: dict observation
            reward: scalar float
            done: episode termination flag
            info: extra logging info
        """
        raise NotImplementedError

    @abstractmethod
    def seed(self, seed: int) -> None:
        """Optional explicit seeding interface."""
        raise NotImplementedError

    def close(self) -> None:
        """Optional clean-up hook."""
        pass
