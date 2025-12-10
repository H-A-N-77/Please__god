# vec_rl/envs/vec_env_v1.py
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np

from vec_rl.envs.base_env import BaseEnv
from vec_rl.envs.topology import Topology, RSUNode, FlowNode, RSULink, FlowCoverage, load_topology
from vec_rl.training.config import EnvConfig


class VecEnvV1(BaseEnv):
    """
    Minimal VEC environment (single static topology) for Stage 1.

    - Uses a pre-generated Topology from JSON.
    - Simplified queueing model:
        * Each flow k generates deterministic load: task_size * arrival_rate per step.
        * Action chooses a RSU for each flow (assignment).
        * Each RSU j has a single backlog (work units), served at compute_capacity per step.
    - Reward: negative total backlog (proxy for delay).

    Observation dict (for future GNN use):
        rsu_features: List[List[float]]  shape [num_rsu, F_rsu]
        flow_features: List[List[float]] shape [num_flow, F_flow]
        rsu_edge_index: List[List[int]]  shape [2, E_rr]
        rsu_edge_attr: List[List[float]] shape [E_rr, D_rr]
        flow_rsu_edge_index: List[List[int]]  shape [2, E_fr]
        flow_rsu_edge_attr: List[List[float]] shape [E_fr, D_fr]
        step: int
    """

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self._rng = random.Random()

        # --------------------------------------------------------------
        # 多拓扑支持：
        #   - 如果 cfg.topology_paths 非空：预加载所有拓扑到 _topology_pool
        #   - 否则：退化为单拓扑，只加载 cfg.topology_path
        # --------------------------------------------------------------
        if getattr(cfg, "topology_paths", None):
            topo_paths: List[str] = list(cfg.topology_paths)
        else:
            topo_paths: List[str] = [cfg.topology_path]

        # 预加载所有拓扑 JSON
        self._topology_pool: List[Topology] = [
            self._load_topology(p) for p in topo_paths
        ]

        # 先用第一个拓扑初始化内部结构；
        # 如需每个 episode 随机拓扑，在 reset() 中切换。
        self._apply_topology(self._topology_pool[0])

        # backlog per RSU (work units)
        self._backlog = [0.0 for _ in range(self.num_rsus)]
        self._step_count = 0

    def _apply_topology(self, topo: Topology) -> None:
        """
        根据给定的 Topology 对象刷新内部结构。
        多拓扑模式下，每次切换拓扑都要调用这个函数。
        """
        self._topology = topo

        self._rsus = topo.rsus
        self._flows = topo.flows
        self._rsu_links = topo.rsu_links
        self._flow_cov = topo.flow_coverage

        self.num_rsus = len(self._rsus)
        self.num_flows = len(self._flows)

        # Precompute coverage map: flow_id -> List[rsu_id]
        self._flow_to_rsus: Dict[int, List[int]] = {}
        for cov in self._flow_cov:
            self._flow_to_rsus.setdefault(cov.flow_id, []).append(cov.rsu_id)

    # ------------------------------------------------------------------
    # BaseEnv interface
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed(seed)
        self._step_count = 0

        # ----------------------------------------------------------
        # 如果配置了多拓扑 + 开启 random_topology_per_episode，
        # 则在每个 episode 开始时，从 _topology_pool 里随机采样一个拓扑。
        # 否则保持当前拓扑不变（默认为第一个）。
        # ----------------------------------------------------------
        use_multi = (
                getattr(self.cfg, "topology_paths", None) not in (None, [])
                and getattr(self.cfg, "random_topology_per_episode", False)
        )

        if use_multi and getattr(self, "_topology_pool", None):
            topo = self._rng.choice(self._topology_pool)
            self._apply_topology(topo)

        # 每次 reset 都按当前拓扑重新初始化 backlog
        self._backlog = [0.0 for _ in range(self.num_rsus)]
        return self._build_obs()

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self._step_count += 1

        assignment = action.get("assignment", None)
        if not isinstance(assignment, (list, tuple)) or len(assignment) != self.num_flows:
            # Fallback: if action is malformed, assign each flow to its first covered RSU if exists,
            # otherwise to RSU 0.
            assignment = []
            for flow in self._flows:
                rsu_list = self._flow_to_rsus.get(flow.id, [])
                if rsu_list:
                    assignment.append(rsu_list[0])
                else:
                    assignment.append(0)

                # 1) arrivals: each flow generates stochastic load (Poisson arrivals) and is assigned to some RSU
        for flow_idx, flow in enumerate(self._flows):
            rsu_id_raw = assignment[flow_idx]
            rsu_id = self._choose_valid_rsu(flow.id, rsu_id_raw)

            # arrival_rate 作为 Poisson 参数 λ，task_size 作为每个任务的工作量
            lam = max(float(flow.arrival_rate), 0.0)
            # 注意：lam 可以 < 1，相当于“有时到达，有时不来”
            n_arrivals = np.random.poisson(lam)
            load = float(flow.task_size) * float(n_arrivals)

            if load > 0.0:
                self._backlog[rsu_id] += load

        # 2) service: each RSU processes up to its compute_capacity
        for j, rsu in enumerate(self._rsus):
            service = min(self._backlog[j], rsu.compute_capacity)
            self._backlog[j] -= service

        # 3) reward: negative total backlog (proxy for delay / violation)
        total_backlog = sum(self._backlog)
        reward = -float(total_backlog)

        done = self._step_count >= self.cfg.max_steps

        obs = self._build_obs()
        info = {
            "step": self._step_count,
            "rsu_backlog": list(self._backlog),
            "total_backlog": total_backlog,
        }
        return obs, reward, done, info

    def seed(self, seed: int) -> None:
        self._rng.seed(seed)

    def close(self) -> None:
        # Nothing special for now
        pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_topology(self, path: str) -> Topology:
        return load_topology(path)

    def _choose_valid_rsu(self, flow_id: int, rsu_id_raw: Any) -> int:
        """
        Ensure the chosen RSU is in the coverage set for this flow.
        If not, fall back to the first covered RSU, or 0 if none defined.
        """
        allowed = self._flow_to_rsus.get(flow_id, [])
        if not allowed:
            return 0

        try:
            rsu_id = int(rsu_id_raw)
        except (TypeError, ValueError):
            return allowed[0]

        if rsu_id in allowed:
            return rsu_id
        else:
            return allowed[0]

    def _build_obs(self) -> Dict[str, Any]:
        # RSU features: [backlog, compute_capacity, price]
        rsu_features: List[List[float]] = []
        for j, rsu in enumerate(self._rsus):
            rsu_features.append([
                float(self._backlog[j]),
                float(rsu.compute_capacity),
                float(rsu.price),
            ])

        # Flow features: [task_size, arrival_rate]
        flow_features: List[List[float]] = []
        for flow in self._flows:
            flow_features.append([
                float(flow.task_size),
                float(flow.arrival_rate),
            ])

        # RSU-RSU edges: index + attr [base_delay, capacity]
        rsu_edge_index: List[List[int]] = [[], []]
        rsu_edge_attr: List[List[float]] = []
        for link in self._rsu_links:
            rsu_edge_index[0].append(link.src)
            rsu_edge_index[1].append(link.dst)
            rsu_edge_attr.append([
                float(link.base_delay),
                float(link.capacity),
            ])

        # Flow-RSU edges: index + attr [distance]
        flow_rsu_edge_index: List[List[int]] = [[], []]
        flow_rsu_edge_attr: List[List[float]] = []
        for cov in self._flow_cov:
            flow = self._flows[cov.flow_id]
            rsu = self._rsus[cov.rsu_id]
            dist = math.sqrt((flow.x - rsu.x) ** 2 + (flow.y - rsu.y) ** 2) + 1e-8
            flow_rsu_edge_index[0].append(cov.flow_id)
            flow_rsu_edge_index[1].append(cov.rsu_id)
            flow_rsu_edge_attr.append([float(dist)])

        obs: Dict[str, Any] = {
            "rsu_features": rsu_features,
            "flow_features": flow_features,
            "rsu_edge_index": rsu_edge_index,
            "rsu_edge_attr": rsu_edge_attr,
            "flow_rsu_edge_index": flow_rsu_edge_index,
            "flow_rsu_edge_attr": flow_rsu_edge_attr,
            "step": self._step_count,
        }
        return obs
