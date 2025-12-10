# vec_rl/registry.py
from __future__ import annotations

from typing import Any, Callable, Dict

from vec_rl.envs.dummy_env import DummyEnv
from vec_rl.envs.vec_env_v1 import VecEnvV1
from vec_rl.agents.random_agent import RandomScalarAgent
from vec_rl.agents.random_vec_agent import RandomVecAgent
from vec_rl.agents.greedy_vec_agent import GreedyVecAgent
from vec_rl.agents.ppo_graph_agent import PPOGraphAgent
from vec_rl.training.config import EnvConfig, AgentConfig

EnvBuilder = Callable[[EnvConfig], Any]
AgentBuilder = Callable[[AgentConfig, Any], Any]

_ENV_BUILDERS: Dict[str, EnvBuilder] = {}
_AGENT_BUILDERS: Dict[str, AgentBuilder] = {}


def register_env(name: str, builder: EnvBuilder) -> None:
    if name in _ENV_BUILDERS:
        raise ValueError(f"Env already registered: {name}")
    _ENV_BUILDERS[name] = builder


def register_agent(name: str, builder: AgentBuilder) -> None:
    if name in _AGENT_BUILDERS:
        raise ValueError(f"Agent already registered: {name}")
    _AGENT_BUILDERS[name] = builder


def make_env(name: str, cfg: EnvConfig) -> Any:
    if name not in _ENV_BUILDERS:
        raise KeyError(f"Unknown env id: {name}")
    return _ENV_BUILDERS[name](cfg)


def make_agent(name: str, cfg: AgentConfig, env: Any) -> Any:
    if name not in _AGENT_BUILDERS:
        raise KeyError(f"Unknown agent id: {name}")
    return _AGENT_BUILDERS[name](cfg, env)


# ----------------------------------------------------------------------
# Default registrations
# ----------------------------------------------------------------------


def _build_dummy_env(cfg: EnvConfig) -> DummyEnv:
    return DummyEnv(
        max_steps=cfg.max_steps,
        noise_std=cfg.noise_std,
    )


def _build_vec_v1_env(cfg: EnvConfig) -> VecEnvV1:
    return VecEnvV1(cfg)


def _build_random_scalar_agent(cfg: AgentConfig, env: Any) -> RandomScalarAgent:
    # env is unused for this simple agent, but kept for future interface一致性
    return RandomScalarAgent(seed=cfg.seed)


def _build_random_vec_agent(cfg: AgentConfig, env: Any) -> RandomVecAgent:
    return RandomVecAgent(cfg, env)


def _build_greedy_vec_agent(cfg: AgentConfig, env: Any) -> GreedyVecAgent:
    return GreedyVecAgent(cfg, env)


def _build_ppo_graph_agent(cfg: AgentConfig, env: Any) -> PPOGraphAgent:
    return PPOGraphAgent(cfg, env)


register_env("dummy", _build_dummy_env)
register_env("vec_v1", _build_vec_v1_env)

register_agent("random_scalar", _build_random_scalar_agent)
register_agent("random_vec", _build_random_vec_agent)
register_agent("greedy_vec", _build_greedy_vec_agent)
register_agent("ppo_graph", _build_ppo_graph_agent)
