"""Two-tier fat-tree above HBI clusters (v1).

Cluster shape (same as dragonfly_plus / hyperx): 8 servers fully meshed plus
one HBI ToR switch wired to all 8 servers.

Above the ToR layer:
  - g groups, each group holding a HBI ToR switches (a clusters per group).
  - One spine per group, connected to every ToR in its group (1 x a bipartite).
  - One superspine, connected to every spine (single bundle of size g).

n = 8 * g * a servers; g * a ToRs; g spines; 1 superspine.

Note: this file uses the dragonfly_plus naming convention (g = number of
groups, a = ToRs per group), so --g and --a mean the same thing in both topologies.

Future work hooks: the spec anticipates varying the number of superspines and
adding superspine layers; both would change only `_build` below.
"""

from __future__ import annotations

import math

from .constructs import SERVERS_PER_TOR, Topology
from .registry import register


@register("fat_tree_v1")
class FatTreeV1(Topology):

    @classmethod
    def from_params(cls, g: int, a: int) -> "FatTreeV1":
        if g < 1 or a < 1:
            raise ValueError(f"need g>=1 and a>=1, got g={g}, a={a}")
        t = cls({"g": g, "a": a})
        t._build(g, a)
        return t

    @classmethod
    def from_n(cls, n: int, **kwargs) -> "FatTreeV1":
        # Balanced default: g == a, so n = 8 * g^2.
        g = max(1, round(math.sqrt(n / SERVERS_PER_TOR)))
        a = max(1, round(n / (SERVERS_PER_TOR * g)))
        return cls.from_params(g=g, a=a)

    def _build(self, g: int, a: int) -> None:
        clusters = self._add_server_clusters(num_clusters=g * a)
        leaves = self._add_tor_switches(clusters)  # one HBI ToR per cluster

        # One spine per group; wire it to that group's a ToRs.
        spine_ids: list[int] = []
        for grp in range(g):
            spine = self._add_node("switch", layer="spine", group=grp)
            spine_ids.append(spine)
            group_leaves = leaves[grp * a:(grp + 1) * a]
            for leaf in group_leaves:
                self._add_edge(leaf, spine)

        # Single superspine on top, connected to every spine.
        superspine = self._add_node("switch", layer="superspine")
        for s in spine_ids:
            self._add_edge(s, superspine)
