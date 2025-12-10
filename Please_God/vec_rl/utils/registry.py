# vec_rl/utils/registry.py
from __future__ import annotations

from typing import Any, Callable, Dict


class Registry:
    def __init__(self):
        self._map: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> None:
        if name in self._map:
            raise ValueError(f"Name already registered: {name}")
        self._map[name] = fn

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self._map:
            raise KeyError(f"Name not found in registry: {name}")
        return self._map[name]

    def build(self, name: str, *args, **kwargs) -> Any:
        return self.get(name)(*args, **kwargs)
