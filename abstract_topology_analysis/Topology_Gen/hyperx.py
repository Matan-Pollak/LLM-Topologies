"""HyperX: each cluster has 8 servers (fully meshed) + 1 switch (the HyperX
vertex). Switches form a D-dimensional grid where two switches share an edge
iff they differ in exactly one coordinate (so along each axis, all switches
that share the other coords form a clique).

Parameter:
  L : tuple of dimension sizes, e.g. (4, 4) for a 4x4 HyperX. The number of
      dimensions D = len(L) is user-controlled; each dimension size is too.

n = 8 * prod(L) servers.

Max server-to-server hop distance = 1 (src -> src switch) + D (across all
dimensions of the switch grid) + 1 (dst switch -> dst server) = D + 2.
"""

from __future__ import annotations

import math
from itertools import product

from .constructs import SERVERS_PER_TOR, Topology
from .registry import register


@register("hyperx")
class HyperX(Topology):

    @classmethod
    def from_params(cls, L) -> "HyperX":
        L = tuple(int(x) for x in L)
        if not L or any(x < 2 for x in L):
            raise ValueError(f"each dimension must be >=2, got L={L}")
        t = cls({"L": "x".join(str(x) for x in L)})
        t._build(L)
        return t

    @classmethod
    def from_n(cls, n: int, **kwargs) -> "HyperX":
        dims = kwargs.get("dims", 2)
        # Pick equal dimension sizes a so that a**dims ~ n/8.
        a = max(2, round((n / SERVERS_PER_TOR) ** (1 / dims)))
        return cls.from_params(L=(a,) * dims)

    def _build(self, L: tuple[int, ...]) -> None:
        num_switches = 1
        for x in L:
            num_switches *= x

        clusters = self._add_server_clusters(num_clusters=num_switches)
        tor_ids = self._add_tor_switches(clusters)

        # Map each HyperX coordinate to its switch id.
        coord_to_tor: dict[tuple[int, ...], int] = {
            coord: tor_ids[idx]
            for idx, coord in enumerate(product(*(range(x) for x in L)))
        }

        # Edge iff exactly one coord differs. Iterate per axis, add upper-tri.
        for coord, u in coord_to_tor.items():
            for axis, size in enumerate(L):
                for new_val in range(coord[axis] + 1, size):
                    other = coord[:axis] + (new_val,) + coord[axis + 1:]
                    self._add_edge(u, coord_to_tor[other])
