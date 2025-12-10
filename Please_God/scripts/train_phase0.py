# scripts/train_phase0.py
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from vec_rl.training.config import EnvConfig, AgentConfig, TrainConfig, Phase0Config
from vec_rl.training.runner import Runner
from vec_rl.utils.seeding import set_global_seed
from vec_rl.utils.logging import get_logger


def load_phase0_config(path: str | Path) -> Phase0Config:
    # 显式用 UTF-8 读取配置文件，避免 Windows 默认 GBK 解码失败
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    env_cfg = EnvConfig(**raw.get("env", {}))
    agent_cfg = AgentConfig(**raw.get("agent", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))

    return Phase0Config(env=env_cfg, agent=agent_cfg, train=train_cfg)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase0_dummy.yaml",
        help="Path to Phase 0 YAML config.",
    )
    args = parser.parse_args()

    cfg = load_phase0_config(args.config)

    # Set global seed
    used_seed = set_global_seed(cfg.agent.seed)
    logger = get_logger("phase0")
    logger.info(f"Global seed set to {used_seed}")
    logger.info(f"Env id = {cfg.env.env_id}, Agent id = {cfg.agent.agent_id}")

    runner = Runner(cfg, logger_name="phase0")
    runner.run()

    # 如果是 PPOGraphAgent，则简单保存一个 checkpoint 方便后续 eval 使用
    try:
        from pathlib import Path
        import torch
        from vec_rl.agents.ppo_graph_agent import PPOGraphAgent

        if isinstance(runner.agent, PPOGraphAgent):
            ckpt_dir = Path("checkpoints")
            ckpt_dir.mkdir(exist_ok=True)
            ckpt_path = ckpt_dir / "vec_v1_ppo_graph.pt"

            # 假设 PPOGraphAgent 里有 self.model（ActorCriticGraph）
            torch.save(runner.agent.model.state_dict(), ckpt_path)
            logger.info(f"Saved PPO checkpoint to {ckpt_path}")
    except Exception as e:
        logger.warning(f"Failed to save PPO checkpoint: {e}")



if __name__ == "__main__":
    main()
