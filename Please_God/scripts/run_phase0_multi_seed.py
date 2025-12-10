# scripts/run_phase0_multi_seed.py
from __future__ import annotations

import argparse
import statistics
from pathlib import Path
from typing import List, Tuple

from .train_phase0 import load_phase0_config
from vec_rl.training.runner import Runner
from vec_rl.utils.seeding import set_global_seed
from vec_rl.utils.logging import get_logger
from vec_rl.registry2 import make_env
from vec_rl.agents.ppo_graph_agent import PPOGraphAgent


def train_and_eval_one_seed(
    config_path: str | Path,
    seed: int,
    episodes: int,
) -> Tuple[float, float]:
    """
    对单个 seed:
      1) 加载配置并设置 cfg.agent.seed = seed
      2) 训练一次 PPO
      3) 用 deterministic 策略评估 episodes 集，返回 (mean, std)
    """
    config_path = Path(config_path)
    cfg = load_phase0_config(config_path)
    cfg.agent.seed = seed

    # ----- 训练阶段 -----
    train_logger = get_logger(f"phase0_seed_{seed}")
    used_seed = set_global_seed(seed)
    train_logger.info(f"[Seed {seed}] Global seed set to {used_seed}")
    train_logger.info(
        f"[Seed {seed}] Env id = {cfg.env.env_id}, Agent id = {cfg.agent.agent_id}"
    )

    runner = Runner(cfg, logger_name=f"phase0_seed_{seed}")
    runner.run()

    agent = runner.agent
    if not isinstance(agent, PPOGraphAgent):
        raise TypeError(
            "run_phase0_multi_seed 目前只针对 PPOGraphAgent 设计，"
            "请确认 config.agent.agent_id 对应的是 PPOGraphAgent。"
        )

    # ----- 评估阶段 -----
    eval_logger = get_logger(f"eval_seed_{seed}")
    used_seed = set_global_seed(seed)
    eval_logger.info(f"[Seed {seed}] [Eval] Global seed set to {used_seed}")

    env = make_env(cfg.env.env_id, cfg.env)
    returns: List[float] = []

    for ep in range(1, episodes + 1):
        obs = env.reset()
        done = False
        ep_return = 0.0
        ep_len = 0

        while not done:
            # 尽量用确定性策略，如果没有该接口则退回到 stochatic act()
            if hasattr(agent, "act_deterministic"):
                action = agent.act_deterministic(obs)
            else:
                action = agent.act(obs)

            next_obs, reward, done, info = env.step(action)
            ep_return += reward
            ep_len += 1
            obs = next_obs

        returns.append(ep_return)
        eval_logger.info(
            f"[Seed {seed}] [Eval] Episode {ep} return={ep_return:.3f}, length={ep_len}"
        )

    env.close()

    mean_ret = statistics.mean(returns)
    std_ret = statistics.pstdev(returns) if len(returns) > 1 else 0.0
    eval_logger.info(
        f"[Seed {seed}] [Eval] Finished {episodes} episodes, "
        f"mean_return={mean_ret:.3f}, std={std_ret:.3f}"
    )
    return mean_ret, std_ret


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase0 多 seed 训练 + 评估脚本（仅支持 PPOGraphAgent）"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Phase0 配置文件路径，例如 configs/vec_v1_ppo_dummy_gnn.yaml",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        required=True,
        help="要运行的随机种子列表，例如：--seeds 0 1 2 3 4",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="每个 seed 评估的 episode 数，默认 100",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config
    seeds: List[int] = args.seeds
    episodes: int = args.episodes

    all_means: List[float] = []
    all_stds: List[float] = []

    print(
        f"Running multi-seed Phase0 experiments for config={config_path}, "
        f"seeds={seeds}, eval_episodes={episodes}"
    )

    for seed in seeds:
        mean_ret, std_ret = train_and_eval_one_seed(config_path, seed, episodes)
        all_means.append(mean_ret)
        all_stds.append(std_ret)

    overall_mean = statistics.mean(all_means)
    overall_std_across_seeds = (
        statistics.pstdev(all_means) if len(all_means) > 1 else 0.0
    )

    print("=" * 80)
    print(f"Multi-seed summary for config={config_path}")
    for s, m, sd in zip(seeds, all_means, all_stds):
        print(f"  Seed {s:2d}: mean_return={m:8.3f}, std={sd:8.3f}")
    print("-" * 80)
    print(
        f"  Overall mean of means = {overall_mean:8.3f}, "
        f"std over seeds = {overall_std_across_seeds:8.3f}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
