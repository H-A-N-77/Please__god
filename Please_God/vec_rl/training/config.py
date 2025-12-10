# vec_rl/training/config.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List



@dataclass
class EnvConfig:
    env_id: str = "dummy"  # "dummy", "vec_v1", ...
    max_steps: int = 50
    noise_std: float = 0.1  # only used by DummyEnv

    # 兼容原来的单拓扑配置
    topology_path: str = "datasets/debug/topo_0.json"

    # 新增：多拓扑支持。
    # 如果 topology_paths 非空，则优先使用这里的多个 JSON 文件，
    # topology_path 退化为“默认值”或占位，不再实际生效。
    topology_paths: Optional[List[str]] = None

    # 新增：是否在每个 episode 开始时随机选择一个拓扑。
    # - False：即使有多个拓扑，也一直用第一个（方便做 ablation / 对比实验）
    # - True：每次 reset() 时，从 topology_paths 中随机采样一个拓扑
    random_topology_per_episode: bool = False




@dataclass
class AgentConfig:
    agent_id: str = "random_scalar"
    seed: int = 0

    # PPO 超参数（只在 PPOGraphAgent 中使用，其它 agent 会忽略）
    lr: float = 3e-4
    gamma: float = 0.99
    clip_ratio: float = 0.2
    update_epochs: int = 4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    # 训练稳定性相关
    reward_scale: float = 10.0          # 将 reward 除以该系数再喂给 PPO
    gae_lambda: float = 0.95            # GAE 的 λ

    # PPO 采样与 mini-batch 配置
    ppo_rollout_steps: int = 2048       # 至少积累这么多 step 再更新一次
    ppo_minibatch_size: int = 64        # 每个 mini-batch 的步数




@dataclass
class TrainConfig:
    total_episodes: int = 10
    max_steps_per_episode: int = 50
    log_interval: int = 1


@dataclass
class Phase0Config:
    """
    Top-level config for Phase 0 experiments.
    """

    env: EnvConfig = EnvConfig()
    agent: AgentConfig = AgentConfig()
    train: TrainConfig = TrainConfig()
