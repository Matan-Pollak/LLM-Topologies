"""The paper's Fat-tree, in both code bases.

Per 512-GPU partition (one partition if n <= 512): 8 rails (rail j = GPU j of each of the partition's HBIs,
  64 GPUs per rail at full size) and 1 spine linked once to each of the 8 rails; one super-spine linked to every
  partition spine. p = ceil(n / 512) partitions, 9p + 1 switches, n + 9p non-HBI links.

graph_overloading (networkx DiGraphs, used by Figs 4-5, 7-9, Appendix A, power/cost/energy):
  topologies.fat_tree.FatTree(n, switch_ports=128, node_size=8)
Section 6 code (Topology_Gen objects, used by Figs 11-13 and Table 2):
  FatTreeSec6 below (a Topology_Gen.constructs.Topology subclass, not registered)
Power/cost/energy: power_cost_energy.common.fat_tree_table.FatTreeTable with its params.json configuration
  (p = ceil(n / 512), r = 8, s = 1, u = 1).

`check_equivalence()` proves, by neighbourhood signatures with GPU ids fixed, that the three builders
produce the same graph (n = 64 ... 4096).
"""
from __future__ import annotations

from collections import Counter

from . import paths  # noqa: F401  (import wiring)

import networkx as nx
from Topology_Gen import get as sec6_get
from Topology_Gen.constructs import SERVERS_PER_TOR, Topology

# Section 6 sizes used in the paper (see abstract_topology_analysis/cli.py and the saved outputs)
SEC6_DFP = {128: dict(g=4, a=4), 1024: dict(g=32, a=4)}
SEC6_HX = {128: dict(L=(4, 2, 2)), 1024: dict(L=(4, 4, 8))}


def fat_tree_blocks(n: int) -> int:
    """Number of 512-GPU partitions of the Fat-tree at n GPUs."""
    return max(1, -(-n // 512))


# ---------------------------------------------------------------- graph_overloading (networkx DiGraph)

def go_fat_tree(n: int):
    """Fat-tree as the graph_overloading simulators use it (DiGraph, unit capacity and weight)."""
    from topologies.fat_tree import FatTree
    return FatTree(num_nodes=n, switch_ports=128, node_size=8, link_capacity=1.0, link_weight=1.0).convert_to_networkx()


# ---------------------------------------------------------------- Section 6 (Topology_Gen)

class FatTreeSec6(Topology):
    """The paper's Fat-tree in the Section 6 framework. Servers 0..n-1 (cluster c = HBI c), then switches."""
    name = "fat_tree"

    @classmethod
    def from_params(cls, n: int) -> "FatTreeSec6":
        if n % SERVERS_PER_TOR:
            raise ValueError(n)
        t = cls({"n": n})
        clusters = t._add_server_clusters(num_clusters=n // SERVERS_PER_TOR)
        superspine_children = []
        per_block = 64                                     # HBIs per 512-GPU partition
        for b in range(fat_tree_blocks(n)):
            block = clusters[b * per_block:(b + 1) * per_block]
            rails = [t._add_node("switch", layer="rail", block=b, idx=j) for j in range(SERVERS_PER_TOR)]
            spine = t._add_node("switch", layer="spine", block=b)
            for j, rail in enumerate(rails):
                for cl in block:
                    t._add_edge(rail, cl[j])
                t._add_edge(rail, spine)
            superspine_children.append(spine)
        ss = t._add_node("switch", layer="superspine")
        for s in superspine_children:
            t._add_edge(s, ss)
        return t

    @classmethod
    def from_n(cls, n: int, **kwargs) -> "FatTreeSec6":
        return cls.from_params(n)


def sec6_topology(name: str, n: int) -> Topology:
    """name in {"fat_tree", "dragonfly_plus", "hyperx"}."""
    if name == "fat_tree":
        return FatTreeSec6.from_params(n)
    if name == "dragonfly_plus":
        return sec6_get("dragonfly_plus").from_params(**SEC6_DFP[n])
    if name == "hyperx":
        return sec6_get("hyperx").from_params(**SEC6_HX[n])
    raise ValueError(name)


# ---------------------------------------------------------------- equivalence check

def _signature(G: nx.Graph, n: int):
    """Canonical form with GPU ids fixed; switches named by what they connect to (layers inferred)."""
    G = nx.Graph(G)
    rail = {v: frozenset(w for w in G.neighbors(v) if w < n)
            for v in G.nodes if v >= n and any(w < n for w in G.neighbors(v))}
    rest = [v for v in G.nodes if v >= n and v not in rail]
    spine = {v: frozenset(rail[w] for w in G.neighbors(v) if w in rail) for v in rest
             if any(w in rail for w in G.neighbors(v))}
    top = [v for v in rest if v not in spine]
    top_sig = Counter(frozenset(Counter(spine[w] for w in G.neighbors(v) if w in spine).items()) for v in top)
    spine_sig = Counter((spine[v], sum(1 for w in G.neighbors(v) if w in top)) for v in spine)
    hbi = frozenset(frozenset(e) for e in G.edges if e[0] < n and e[1] < n)
    kinds = Counter(("s" if a < n else "w") + ("s" if b < n else "w") for a, b in G.edges)
    return dict(hbi=hbi, rails=Counter(rail.values()), spines=spine_sig, top=top_sig, kinds=kinds,
                n_switches=G.number_of_nodes() - n)


def check_equivalence(sizes=(64, 128, 256, 512, 1024, 2048, 4096)) -> list[dict]:
    """graph_overloading graph vs Section 6 graph vs power/cost/energy FatTreeTable (configured from its
    params.json), per size. identical=True when all three agree."""
    from power_cost_energy.common import paths as pce_paths
    from power_cost_energy.common.fat_tree_table import FatTreeTable, table_fat_tree_config
    params = pce_paths.load_params()
    rows = []
    for n in sizes:
        cfg = table_fat_tree_config(n, params)
        assert cfg == {"p": fat_tree_blocks(n), "r": 8, "s": 1, "u": 1}, (n, cfg)
        g1 = go_fat_tree(n)
        g2 = sec6_topology("fat_tree", n).graph
        g3 = FatTreeTable(n, **cfg, link_capacity=1.0, link_weight=1.0).convert_to_networkx()
        s1, s2, s3 = _signature(g1, n), _signature(g2, n), _signature(g3, n)
        non_hbi = sum(c for k, c in s1["kinds"].items() if k != "ss")
        rows.append({"n": n, "identical": s1 == s2 == s3,
                     "switches": s1["n_switches"], "non_hbi_links": non_hbi})
    return rows


if __name__ == "__main__":
    for r in check_equivalence():
        print(r)
