# scripts/gen_debug_topology.py
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    """
    Debug topology for VecEnvV1.

    设计目标：
    - Flow 0 和 Flow 1 共享 RSU 1 作为瓶颈；
    - 好策略：把 flow 分散到 RSU0 和 RSU2（或者至少尽量少用 RSU1），系统不过载；
    - 坏策略 / 随机策略：经常踩 RSU1，导致 RSU1 长期 rho > 1，backlog 持续增长。

    具体数值：
    - 每个 flow:
        task_size = 1.0
        arrival_rate = 0.7  -> lambda = 0.7
    - RSU compute_capacity:
        RSU0: mu_0 = 1.0
        RSU1: mu_1 = 0.5  (瓶颈)
        RSU2: mu_2 = 1.0

    性质：
    - 单 flow -> RSU0/2:  lambda = 0.7 < mu = 1.0  稳定但有排队
    - 两个 flow 都挤到 RSU1: 2*0.7 = 1.4 > mu_1 = 0.5  必然拥塞
    - 存在好调度：Flow0 -> RSU0, Flow1 -> RSU2  时，所有 RSU rho < 1
    """

    data = {
        "topology_id": "debug_topo_0",
        "rsus": [
            # RSU0: 正常算力
            {"id": 0, "x": 0.0, "y": 0.0, "compute_capacity": 1.0, "price": 1.0},
            # RSU1: 瓶颈，算力刻意压低
            {"id": 1, "x": 1.0, "y": 0.0, "compute_capacity": 0.5, "price": 1.0},
            # RSU2: 正常算力
            {"id": 2, "x": 0.5, "y": 0.8, "compute_capacity": 1.0, "price": 1.0},
        ],
        "flows": [
            # 两个 flow，参数相同
            {"id": 0, "x": 0.2, "y": 0.1, "task_size": 1.0, "arrival_rate": 0.7},
            {"id": 1, "x": 0.8, "y": 0.2, "task_size": 1.0, "arrival_rate": 0.7},
        ],
        "rsu_links": [
            {"from": 0, "to": 1, "capacity": 10.0, "base_delay": 1.0},
            {"from": 1, "to": 2, "capacity": 10.0, "base_delay": 1.0},
            {"from": 2, "to": 0, "capacity": 10.0, "base_delay": 1.0},
        ],
        "flow_coverage": [
            {"flow_id": 0, "rsu_id": 0},
            {"flow_id": 0, "rsu_id": 1},
            {"flow_id": 1, "rsu_id": 1},
            {"flow_id": 1, "rsu_id": 2},
        ],
    }

    out_dir = Path("datasets/debug")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "topo_0.json"

    with out_path.open("w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved debug topology to {out_path}")


if __name__ == "__main__":
    main()
