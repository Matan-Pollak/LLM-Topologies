"""Dragonfly+ with the universal cluster shape (8 servers fully meshed + ToR
switch per cluster). Above the ToR/leaf layer:

  - g groups, each with a leaves (= ToR switches of the group's clusters) and
    a spine switches.
  - Within a group: full bipartite leaf <-> spine (a*a edges).
  - Between groups: spine i of group p connects to spine i of group q for every
    p < q. Each spine gets g-1 global links; every group-pair shares a links.
"""

from __future__ import annotations

import math

from .constructs import SERVERS_PER_TOR, Topology
from .registry import register


@register("dragonfly_plus")
class DragonflyPlus(Topology):

    @classmethod
    def from_params(cls, g: int, a: int) -> "DragonflyPlus":
        if g < 2 or a < 1:
            raise ValueError(f"need g>=2 and a>=1, got g={g}, a={a}")
        t = cls({"g": g, "a": a})
        t._build(g, a)
        return t

    @classmethod
    def from_n(cls, n: int, **kwargs) -> "DragonflyPlus":
        # Balanced: a == g, so n = 8 * g^2.
        g = max(2, round(math.sqrt(n / SERVERS_PER_TOR)))
        return cls.from_params(g=g, a=g)

    def _build(self, g: int, a: int) -> None:
        clusters = self._add_server_clusters(num_clusters=g * a)
        leaves = self._add_tor_switches(clusters)  # one ToR per cluster

        spine_ids: list[list[int]] = []
        for grp in range(g):
            row = [self._add_node("switch", layer="spine", group=grp, idx=i)
                   for i in range(a)]
            spine_ids.append(row)

        # Within-group full bipartite leaf <-> spine.
        for grp in range(g):
            group_leaves = leaves[grp * a:(grp + 1) * a]
            for leaf in group_leaves:
                for spine in spine_ids[grp]:
                    self._add_edge(leaf, spine)

        # Inter-group spine links: spine i of group p <-> spine i of group q (p<q).
        for p in range(g):
            for q in range(p + 1, g):
                for i in range(a):
                    self._add_edge(spine_ids[p][i], spine_ids[q][i])
