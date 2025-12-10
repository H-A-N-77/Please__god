# vec_rl/agents/base_agent.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    """
    Minimal agent interface.

    Phase 0: no training, just act() hook.
    Later phases will add update(), save(), load() etc.
    """

    @abstractmethod
    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """Given observation, return action dict."""
        raise NotImplementedError

    def update(self, *args, **kwargs) -> Dict[str, Any]:
        """
        Placeholder for training.

        Returns:
            A dict of metrics for logging.
        """
        return {}
