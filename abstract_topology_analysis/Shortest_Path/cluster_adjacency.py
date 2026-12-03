"""Disconnected-server bookkeeping for the strict-with-fallback `--noit` rule.

A server has exactly one direct uplink to its rail/ToR switch. When that
server-to-switch edge fails, the server becomes disconnected from the
switch fabric and can reach the rest of the topology only through its HBI
K_8 mesh peers. The `--noit` rule allows the no-server-transit policy to
be relaxed *only* for pairs where one endpoint is such a disconnected
server, and *only* through that server's own cluster peers.

Other failure types (switch-switch, intra-HBI server-server) do not create
an opening: pairs blocked by them remain unreachable under no-server-transit.
"""

from __future__ import annotations

from typing import Iterable

from Topology_Gen.constructs import Topology


def disconnected_servers(topology: Topology,
                         failed_edges: Iterable) -> set[int]:
    """Servers whose direct uplink to a switch is in the failed set.

    Returns the set of server endpoints of failed server-switch edges.
    """
    nodes = topology.nodes
    out: set[int] = set()
    for fe in failed_edges:
        a, b = tuple(fe)
        na, nb = nodes.get(a), nodes.get(b)
        if na is None or nb is None:
            continue
        if na.kind == "server" and nb.kind == "switch":
            out.add(a)
        elif nb.kind == "server" and na.kind == "switch":
            out.add(b)
    return out


def cluster_peers(topology: Topology, server_id: int) -> set[int]:
    """Other servers in the same HBI cluster as `server_id` (size 7)."""
    nodes = topology.nodes
    s = nodes.get(server_id)
    if s is None or s.kind != "server":
        return set()
    c = s.meta_dict.get("cluster")
    if c is None:
        return set()
    return {nid for nid, node in nodes.items()
            if node.kind == "server"
            and node.meta_dict.get("cluster") == c
            and nid != server_id}


def peer_sets(topology: Topology,
              servers: Iterable[int]) -> dict[int, set[int]]:
    """Map each disconnected server to its cluster peer set."""
    return {s: cluster_peers(topology, s) for s in servers}
