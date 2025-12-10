# scripts/test_vec_env_v1.py
from __future__ import annotations

import random

from vec_rl.training.config import EnvConfig
from vec_rl.envs.vec_env_v1 import VecEnvV1


def main() -> None:
    cfg = EnvConfig(
        env_id="vec_v1",
        max_steps=10,
        noise_std=0.0,  # not used in VecEnvV1
        topology_path="datasets/debug/topo_0.json",
    )

    env = VecEnvV1(cfg)
    obs = env.reset(seed=0)

    print("Initial obs keys:", list(obs.keys()))
    print("num RSUs:", len(obs["rsu_features"]), "num Flows:", len(obs["flow_features"]))

    for t in range(10):
        # random assignment: for each flow, randomly pick an RSU index
        num_flows = len(obs["flow_features"])
        num_rsus = len(obs["rsu_features"])
        assignment = [random.randint(0, num_rsus - 1) for _ in range(num_flows)]

        action = {"assignment": assignment}
        obs, reward, done, info = env.step(action)

        print(
            f"step={info['step']}, reward={reward:.3f}, "
            f"total_backlog={info['total_backlog']:.3f}, "
            f"rsu_backlog={info['rsu_backlog']}"
        )

        if done:
            break

    env.close()


if __name__ == "__main__":
    main()
