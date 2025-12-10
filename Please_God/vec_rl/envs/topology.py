# vec_rl/envs/topology.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import json


@dataclass
class RSUNode:
    id: int
    x: float
    y: float
    compute_capacity: float
    price: float


@dataclass
class FlowNode:
    id: int
    x: float
    y: float
    task_size: float
    arrival_rate: float


@dataclass
class RSULink:
    src: int
    dst: int
    capacity: float
    base_delay: float


@dataclass
class FlowCoverage:
    flow_id: int
    rsu_id: int


@dataclass
class Topology:
    topology_id: str
    rsus: List[RSUNode]
    flows: List[FlowNode]
    rsu_links: List[RSULink]
    flow_coverage: List[FlowCoverage]


def load_topology(path: str | Path) -> Topology:
    path = Path(path)
    with path.open("r") as f:
        raw = json.load(f)

    rsus = [
        RSUNode(
            id=int(r["id"]),
            x=float(r["x"]),
            y=float(r["y"]),
            compute_capacity=float(r["compute_capacity"]),
            price=float(r["price"]),
        )
        for r in raw.get("rsus", [])
    ]

    flows = [
        FlowNode(
            id=int(fl["id"]),
            x=float(fl["x"]),
            y=float(fl["y"]),
            task_size=float(fl["task_size"]),
            arrival_rate=float(fl["arrival_rate"]),
        )
        for fl in raw.get("flows", [])
    ]

    rsu_links = [
        RSULink(
            src=int(e["from"]),
            dst=int(e["to"]),
            capacity=float(e["capacity"]),
            base_delay=float(e["base_delay"]),
        )
        for e in raw.get("rsu_links", [])
    ]

    flow_cov = [
        FlowCoverage(
            flow_id=int(c["flow_id"]),
            rsu_id=int(c["rsu_id"]),
        )
        for c in raw.get("flow_coverage", [])
    ]

    topo = Topology(
        topology_id=str(raw.get("topology_id", path.stem)),
        rsus=rsus,
        flows=flows,
        rsu_links=rsu_links,
        flow_coverage=flow_cov,
    )
    return topo
