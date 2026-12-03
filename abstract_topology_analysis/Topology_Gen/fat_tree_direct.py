"""Rail-aligned fat-tree (rails wire directly to servers; no per-cluster ToR).

Clusters of 8 servers are fully meshed (constructs._add_server_clusters), with
no ToR switch. Above the clusters:

  - Pods of i clusters each, p pods total (n = 8 * i * p).
  - Per pod: 8 rails. Rail j of pod q connects to server j of every cluster in
    pod q.
  - Per pod: 8 spines. All rails in pod q are fully connected to all spines in
    pod q (8x8 bipartite).
  - One superspine. Every spine in every pod connects to it.

Sizing:
  from_params(n, p)  -- explicit; requires n % (8*p) == 0.
  from_n(n)          -- picks p ~ sqrt(n/8) for balance, rounds n if needed.
"""

from __future__ import annotations

import math

from .constructs import SERVERS_PER_TOR, Topology
from .registry import register


@register("fat_tree_direct")
class FatTreeDirect(Topology):

    @classmethod
    def from_params(cls, n: int, p: int) -> "FatTreeDirect":
        if p < 1 or n < SERVERS_PER_TOR * p:
            raise ValueError(f"need p>=1 and n>=8*p, got n={n}, p={p}")
        if n % (SERVERS_PER_TOR * p) != 0:
            raise ValueError(f"n={n} must be divisible by 8*p={8 * p}")
        t = cls({"n": n, "p": p})
        t._build(n, p)
        return t

    @classmethod
    def from_n(cls, n: int, **kwargs) -> "FatTreeDirect":
        # Balanced default: i ~ p ~ sqrt(n/8). Round n to satisfy 8*i*p = n.
        p = kwargs.get("p")
        if p is None:
            p = max(1, round(math.sqrt(n / SERVERS_PER_TOR)))
        i = max(1, round(n / (SERVERS_PER_TOR * p)))
        return cls.from_params(n=SERVERS_PER_TOR * i * p, p=p)

    def _build(self, n: int, p: int) -> None:
        i = n // (SERVERS_PER_TOR * p)  # clusters per pod
        clusters = self._add_server_clusters(num_clusters=p * i)

        pod_spines: list[list[int]] = []
        for q in range(p):
            pod_cluster_ids = list(range(q * i, (q + 1) * i))

            rails = [self._add_node("switch", layer="rail", pod=q, idx=j)
                     for j in range(SERVERS_PER_TOR)]
            spines = [self._add_node("switch", layer="spine", pod=q, idx=j)
                      for j in range(SERVERS_PER_TOR)]
            pod_spines.append(spines)

            # Rail j connects to server j of every cluster in this pod.
            for j, rail in enumerate(rails):
                for ccid in pod_cluster_ids:
                    self._add_edge(rail, clusters[ccid][j])

            # All rails <-> all spines within the pod (8x8 bipartite).
            for r in rails:
                for s in spines:
                    self._add_edge(r, s)

        superspine = self._add_node("switch", layer="superspine")
        for spines in pod_spines:
            for s in spines:
                self._add_edge(s, superspine)
