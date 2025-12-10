# scripts/eval_agent.py
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import yaml

from vec_rl.training.config import EnvConfig, AgentConfig, TrainConfig, Phase0Config
from vec_rl.registry2 import make_env, make_agent
from vec_rl.utils.seeding import set_global_seed
from vec_rl.utils.logging import get_logger
from vec_rl.agents.ppo_graph_agent import PPOGraphAgent
import torch



def load_phase0_config(path: str | Path) -> Phase0Config:
    # 和 train_phase0.py 保持一致
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    env_cfg = EnvConfig(**raw.get("env", {}))
    agent_cfg = AgentConfig(**raw.get("agent", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))
    return Phase0Config(env=env_cfg, agent=agent_cfg, train=train_cfg)


def run_eval(cfg: Phase0Config, episodes: int, deterministic: bool = False) -> None:
    logger = get_logger("eval")

    # 复用训练时的 seed，保证可复现
    used_seed = set_global_seed(cfg.agent.seed)
    logger.info(f"[Eval] Global seed set to {used_seed}")
    logger.info(f"[Eval] Env id = {cfg.env.env_id}, Agent id = {cfg.agent.agent_id}")

    env = make_env(cfg.env.env_id, cfg.env)
    agent = make_agent(cfg.agent.agent_id, cfg.agent, env)

    # 如果是 PPOGraphAgent，尝试加载训练阶段保存的 checkpoint
    try:
        if isinstance(agent, PPOGraphAgent):
            ckpt_path = Path("checkpoints/vec_v1_ppo_graph.pt")
            if ckpt_path.exists():
                state_dict = torch.load(ckpt_path, map_location="cpu")
                agent.model.load_state_dict(state_dict)
                logger.info(f"[Eval] Loaded PPO checkpoint from {ckpt_path}")
            else:
                logger.warning(
                    f"[Eval] PPO checkpoint not found at {ckpt_path}, "
                    "evaluating untrained PPO policy."
                )
    except Exception as e:
        logger.warning(f"[Eval] Failed to load PPO checkpoint: {e}")


    returns = []

    for ep in range(1, episodes + 1):
        obs = env.reset()
        ep_return = 0.0
        done = False
        steps = 0

        max_steps = cfg.train.max_steps_per_episode

        while not done and steps < max_steps:
            if deterministic and hasattr(agent, "act_deterministic"):
                action = agent.act_deterministic(obs)  # type: ignore[attr-defined]
            else:
                action = agent.act(obs)

            next_obs, reward, done, info = env.step(action)
            ep_return += reward
            obs = next_obs
            steps += 1

        returns.append(ep_return)
        logger.info(f"[Eval] Episode {ep} return={ep_return:.3f}, length={steps}")

    env.close()

    mean_ret = statistics.mean(returns)
    std_ret = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    logger.info(f"[Eval] Finished {episodes} episodes, mean_return={mean_ret:.3f}, std={std_ret:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to Phase 0 YAML config.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use deterministic actions (if agent supports act_deterministic).",
    )
    args = parser.parse_args()

    cfg = load_phase0_config(args.config)
    run_eval(cfg, episodes=args.episodes, deterministic=args.deterministic)


if __name__ == "__main__":
    main()
