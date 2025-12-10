# vec_rl/agents/greedy_vec_agent.py
from __future__ import annotations

import random
from typing import Any, Dict, List

from vec_rl.agents.base_agent import BaseAgent
from vec_rl.training.config import AgentConfig


class GreedyVecAgent(BaseAgent):
    """
    Greedy rule-based agent for VecEnvV1.

    For each flow k:
        - Find all RSUs j that cover this flow (from flow_rsu_edge_index).
        - For each candidate RSU j, compute a cost:
              cost_{k,j} = backlog_j + w_dist * dist_{k,j}
          where:
              backlog_j comes from rsu_features[j][0]
              dist_{k,j} comes from flow_rsu_edge_attr
        - Choose RSU with minimal cost (ties broken randomly).

    This encourages:
        - Avoiding RSUs with large backlog (e.g. bottleneck RSU1),
        - Preferring closer RSUs when backlog is similar.
    """

    def __init__(self, cfg: AgentConfig, env: Any, w_dist: float = 0.5):
        # env is not used directly here, but kept for interface consistency.
        self.cfg = cfg
        self.w_dist = float(w_dist)
        self._rng = random.Random(cfg.seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        rsu_features: List[List[float]] = obs["rsu_features"]
        flow_features: List[List[float]] = obs["flow_features"]
        fr_edge_index: List[List[int]] = obs["flow_rsu_edge_index"]
        fr_edge_attr: List[List[float]] = obs["flow_rsu_edge_attr"]

        num_flows = len(flow_features)
        num_rsus = len(rsu_features)

        # Build adjacency: for each flow_id, list of (rsu_id, dist)
        flow_to_rsus: Dict[int, List[tuple[int, float]]] = {}
        src_list, dst_list = fr_edge_index
        for e_idx, (f_id, r_id) in enumerate(zip(src_list, dst_list)):
            # assume dist is stored as [dist]
            dist = float(fr_edge_attr[e_idx][0])
            flow_to_rsus.setdefault(int(f_id), []).append((int(r_id), dist))

        assignment: List[int] = []

        for flow_id in range(num_flows):
            candidates = flow_to_rsus.get(flow_id, [])

            if not candidates:
                # If no coverage is defined, fallback to RSU 0
                assignment.append(0)
                continue

            best_cost = None
            best_rsus: List[int] = []

            for rsu_id, dist in candidates:
                if rsu_id < 0 or rsu_id >= num_rsus:
                    continue

                backlog_j = float(rsu_features[rsu_id][0])
                # compute_capacity = rsu_features[rsu_id][1]  # not used directly here
                # price_j = rsu_features[rsu_id][2]          # can be used later

                cost = backlog_j + self.w_dist * dist

                if (best_cost is None) or (cost < best_cost):
                    best_cost = cost
                    best_rsus = [rsu_id]
                elif cost == best_cost:
                    best_rsus.append(rsu_id)

            if not best_rsus:
                # Fallback: if all candidates invalid for some reason, use RSU 0
                assignment.append(0)
            else:
                # Break ties randomly for some exploration
                chosen = self._rng.choice(best_rsus)
                assignment.append(int(chosen))

        return {"assignment": assignment}
