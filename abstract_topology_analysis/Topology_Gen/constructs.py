"""Base building blocks shared by every topology.

A topology = nodes (servers + switches) + edges + a fixed wiring rule.
The server-to-ToR layer is identical across all topologies and lives here;
subclasses only add the inter-switch fabric.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Iterator

import networkx as nx

SERVERS_PER_TOR = 8


@dataclass(frozen=True)
class Node:
    id: int
    kind: str  # "server" or "switch"
    meta: tuple = ()  # immutable so Node stays hashable; e.g. (("pod", 2), ("layer", "edge"))

    @property
    def meta_dict(self) -> dict:
        return dict(self.meta)


class Edge(frozenset):
    """Undirected edge between two node ids. Hashable + order-independent."""

    def __new__(cls, u: int, v: int):
        if u == v:
            raise ValueError(f"self-loop not allowed: {u}")
        return super().__new__(cls, (u, v))

    @property
    def endpoints(self) -> tuple[int, int]:
        a, b = sorted(self)
        return a, b

    def __repr__(self) -> str:
        a, b = self.endpoints
        return f"Edge({a}, {b})"


class Topology(ABC):
    """Abstract base for every topology family.

    Subclasses override _wire_fabric() and provide from_params / from_n.
    """

    name: ClassVar[str] = ""  # override in subclass; used for filenames

    def __init__(self, params: dict[str, Any]):
        self.params: dict[str, Any] = dict(params)
        self.nodes: dict[int, Node] = {}
        self.edges: set[Edge] = set()
        self._next_id: int = 0
        self._graph: nx.Graph | None = None

    # ---- construction helpers (called by subclasses) ----

    def _add_node(self, kind: str, **meta) -> int:
        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = Node(id=nid, kind=kind, meta=tuple(sorted(meta.items())))
        self._graph = None
        return nid

    def _add_edge(self, u: int, v: int) -> None:
        self.edges.add(Edge(u, v))
        self._graph = None

    def _add_server_clusters(self, num_clusters: int) -> list[list[int]]:
        """Create num_clusters clusters of SERVERS_PER_TOR servers each, with a
        full intra-cluster server mesh (so any two servers in the same cluster
        are 1 hop apart).

        Server ids are allocated contiguously starting at 0 so they map directly
        to heatmap indices. Returns the per-cluster server-id lists.
        Subclasses then add ToR switches (or rails, etc.) above the clusters.
        """
        if self.nodes:
            raise RuntimeError("_add_server_clusters must be called first")
        clusters: list[list[int]] = []
        for c in range(num_clusters):
            ids = [self._add_node("server", cluster=c) for _ in range(SERVERS_PER_TOR)]
            for a in range(SERVERS_PER_TOR):
                for b in range(a + 1, SERVERS_PER_TOR):
                    self._add_edge(ids[a], ids[b])
            clusters.append(ids)
        return clusters

    def _add_tor_switches(self, clusters: list[list[int]]) -> list[int]:
        """Add one ToR switch per cluster and wire it to that cluster's 8 servers.

        Use only for topologies where each cluster has a single switch above it
        (e.g. HyperX, Dragonfly+). Fat-tree skips this and wires rails directly.
        """
        tor_ids: list[int] = []
        for c, server_ids in enumerate(clusters):
            tor = self._add_node("switch", layer="tor", cluster=c)
            tor_ids.append(tor)
            for s in server_ids:
                self._add_edge(s, tor)
        return tor_ids

    # ---- introspection ----

    @property
    def graph(self) -> nx.Graph:
        if self._graph is None:
            g = nx.Graph()
            g.add_nodes_from(self.nodes)
            g.add_edges_from(e.endpoints for e in self.edges)
            self._graph = g
        return self._graph

    @property
    def servers(self) -> list[int]:
        return [n.id for n in self.nodes.values() if n.kind == "server"]

    @property
    def switches(self) -> list[int]:
        return [n.id for n in self.nodes.values() if n.kind == "switch"]

    @property
    def tor_switches(self) -> list[int]:
        return [n.id for n in self.nodes.values()
                if n.kind == "switch" and n.meta_dict.get("layer") == "tor"]

    @property
    def n(self) -> int:
        return len(self.servers)

    def instance_key(self) -> str:
        parts = "_".join(f"{k}{v}" for k, v in sorted(self.params.items()))
        return f"{self.name}_{parts}" if parts else self.name

    def iter_edges(self) -> Iterator[Edge]:
        return iter(self.edges)

    # ---- persistence ----

    def save_edges(self, path: str) -> None:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["u", "v"])
            for e in sorted(self.edges, key=lambda x: x.endpoints):
                a, b = e.endpoints
                w.writerow([a, b])

    # ---- abstract surface ----
    # Subclasses implement from_params (canonical builder) and from_n (size
    # by total server count). Both should call _add_server_clusters first.

    @classmethod
    @abstractmethod
    def from_params(cls, **kwargs) -> "Topology":
        """Canonical constructor: pick params, build the topology."""

    @classmethod
    @abstractmethod
    def from_n(cls, n: int, **kwargs) -> "Topology":
        """Build by total server count; extra kwargs are topology-specific knobs."""
