# vec_rl/agents/random_vec_agent.py
from __future__ import annotations

import random
from typing import Any, Dict, List

from vec_rl.agents.base_agent import BaseAgent
from vec_rl.training.config import AgentConfig


class RandomVecAgent(BaseAgent):
    """
    Random agent for VecEnvV1.

    For each flow k:
        - Read flow_rsu_edge_index from obs
        - Collect all candidate RSUs that cover this flow
        - Uniformly sample one RSU from candidates

    If a flow has no coverage defined, fallback to sampling from all RSUs.
    """

    def __init__(self, cfg: AgentConfig, env: Any):
        self.cfg = cfg
        self._rng = random.Random(cfg.seed)

    def act(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        rsu_features: List[List[float]] = obs["rsu_features"]
        flow_features: List[List[float]] = obs["flow_features"]
        fr_edge_index: List[List[int]] = obs["flow_rsu_edge_index"]

        num_flows = len(flow_features)
        num_rsus = len(rsu_features)

        # Build adjacency: flow_id -> list of rsu_id
        flow_to_rsus: Dict[int, List[int]] = {}
        src_list, dst_list = fr_edge_index
        for f_id, r_id in zip(src_list, dst_list):
            f = int(f_id)
            r = int(r_id)
            if 0 <= r < num_rsus:
                flow_to_rsus.setdefault(f, []).append(r)

        assignment: List[int] = []

        for flow_id in range(num_flows):
            candidates = flow_to_rsus.get(flow_id)

            if not candidates:
                # If no coverage info, fallback to all RSUs
                candidates = list(range(num_rsus))

            chosen = self._rng.choice(candidates)
            assignment.append(int(chosen))

        return {"assignment": assignment}
