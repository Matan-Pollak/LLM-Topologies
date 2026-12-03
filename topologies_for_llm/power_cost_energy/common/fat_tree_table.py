"""
Parametric Fat-tree builder used for the component counts and the routed energy analysis:

    links = n + (r*s + s*u) * p

    p partitions; each has r rail switches and s spines; every rail connects to every
    spine of its partition; every spine connects to each of the u super-spines (shared).

The paper's Fat-tree (params.json -> table1.fat_tree) has 512-GPU partitions, p = ceil(n / 512),
with r = 8 rails, s = 1 spine and u = 1 super-spine. With these values the graph is the one
graph_overloading/topologies/fat_tree.py builds from 128-port switches (pipeline step s00 checks this).

GPU -> rail assignment: a rail connects the GPUs with the same index j (0..7) across HBI domains.
A partition has r/8 rails per index, each serving a contiguous block of HBI domains.
Hop counts: same HBI 1 | same rail 2 | same partition 4 | different partition 6.
"""
from __future__ import annotations

from typing import Any, Dict, List

import networkx as nx
import numpy as np

from . import paths  # noqa: F401  (sets sys.path for graph_overloading)
from topologies.abstract_topology import Topology, TopologyBuildResult


def table_fat_tree_config(n: int, params: dict) -> dict:
    """Configuration of the paper's Fat-tree at n GPUs: p = ceil(n / gpus_per_partition) partitions."""
    c = params["table1"]["fat_tree"]
    return {"p": max(1, -(-n // c["gpus_per_partition"])), "r": c["r"], "s": c["s"], "u": c["u"]}


class FatTreeTable(Topology):
    def __init__(self, num_nodes: int, *, p: int, r: int, s: int, u: int, node_size: int = 8,
                 link_capacity: float = 1.0, link_weight: float = 1.0) -> None:
        super().__init__(num_nodes)
        H = node_size
        if num_nodes % (p * H) or r % H:
            raise ValueError("need n divisible by p*node_size and r divisible by node_size")
        domains_per_partition = num_nodes // (p * H)
        if domains_per_partition % (r // H):
            raise ValueError("HBI domains per partition must split evenly over r/node_size rail blocks")
        self.p, self.r, self.s, self.u, self.H = p, r, s, u, H
        self.link_capacity, self.link_weight = float(link_capacity), float(link_weight)
        self._cached_build: TopologyBuildResult | None = None

    def build_topology(self) -> TopologyBuildResult:
        n, p, r, s, u, H = self.num_nodes, self.p, self.r, self.s, self.u, self.H
        gpus_per_part = n // p
        domains_per_part = gpus_per_part // H
        blocks = r // H                              # rails per GPU index inside a partition
        domains_per_block = domains_per_part // blocks

        rail_base = n
        spine_base = rail_base + p * r
        super_base = spine_base + p * s
        total = super_base + u

        def rail_of(g: int) -> int:
            part, local = divmod(g, gpus_per_part)
            dom, j = divmod(local, H)
            return rail_base + part * r + (dom // domains_per_block) * H + j

        eu: List[int] = []
        ev: List[int] = []

        def add(a: int, b: int) -> None:
            eu.extend((a, b)); ev.extend((b, a))

        for d in range(n // H):                      # HBI full mesh
            for a in range(H):
                for b in range(a + 1, H):
                    add(d * H + a, d * H + b)
        gpu_to_rail = np.array([rail_of(g) for g in range(n)], dtype=np.int32)
        for g in range(n):                           # GPU - rail
            add(g, int(gpu_to_rail[g]))
        for part in range(p):                        # rail - spine (full bipartite per partition)
            for ri in range(r):
                for si in range(s):
                    add(rail_base + part * r + ri, spine_base + part * s + si)
        for part in range(p):                        # spine - super-spine
            for si in range(s):
                for ui in range(u):
                    add(spine_base + part * s + si, super_base + ui)

        edges = np.column_stack((np.asarray(eu, np.int32), np.asarray(ev, np.int32)))
        m = edges.shape[0]
        meta: Dict[str, Any] = {
            "topology": "FatTree",
            "num_gpus": n,
            "params": {"p": p, "r": r, "s": s, "u": u},
            "counts": {
                "total_nodes_including_switches": int(total),
                "rails": p * r, "spines": p * s, "superspines": u,
            },
            "gpu_to_rail": gpu_to_rail,
        }
        res = TopologyBuildResult(
            edges=edges,
            attrs={"capacity": np.full(m, self.link_capacity, np.float32),
                   "weight": np.full(m, self.link_weight, np.float32)},
            meta=meta,
        )
        self._cached_build = res
        return res

    def convert_to_networkx(self) -> nx.DiGraph:
        res = self._cached_build or self.build_topology()
        G = nx.DiGraph()
        G.add_nodes_from(range(res.meta["counts"]["total_nodes_including_switches"]))
        cap, w = res.attrs["capacity"], res.attrs["weight"]
        for idx, (a, b) in enumerate(res.edges):
            G.add_edge(int(a), int(b), edge_id=idx, capacity=float(cap[idx]), weight=float(w[idx]))
        G.graph["meta"] = res.meta
        return G
