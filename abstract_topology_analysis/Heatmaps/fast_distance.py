"""In-memory BFS-based replacement for `Heatmaps.plot.distance_matrix`.

The original `distance_matrix` round-trips through a CSV of every (src, dst)
pair plus their stored ECMP paths, then walks the dataframe row-by-row with
`df.iterrows()`. For n=512 / L4x4x4 that loop is the dominant cost of
`delta_avg_failure_histogram`, which calls it once per failure unit.

This module skips the CSV entirely: build an adjacency list once, then BFS
from each server. Result is bit-identical to the original (modulo the -1
unreachable marker -> NaN convention, which both functions already use).
"""

from __future__ import annotations

from collections import deque
from itertools import combinations
from typing import Iterable

import numpy as np

from Topology_Gen.constructs import Topology
from Shortest_Path.update import _expand_cluster_cascades, _normalize_failed
from Shortest_Path.cluster_adjacency import disconnected_servers, peer_sets


def _build_adjacency(topology: Topology,
                     failed: set[frozenset]) -> dict[int, list[int]]:
    adj: dict[int, list[int]] = {n: [] for n in topology.nodes}
    for e in topology.edges:
        a, b = e.endpoints
        if frozenset((a, b)) in failed:
            continue
        adj[a].append(b)
        adj[b].append(a)
    return adj


def distance_matrix_fast(topology: Topology,
                         failed_edges: Iterable[tuple[int, int]] = (),
                         forbid_server_transit: int = 0) -> np.ndarray:
    """Return the n x n server-server hop-distance matrix (NaN = unreachable).

    Matches `Heatmaps.plot.distance_matrix` semantics:
      - Server ids in sorted order map to matrix rows/cols.
      - Failed edges are expanded via the HBI cluster cascade (both levels 1
        and 2 — cascade is unaffected by the strict flag).
      - `forbid_server_transit` is a 3-level int: 0 (off), 1 (--noit),
        2 (--maxnoit). Levels 1 and 2 both run a first BFS that forbids any
        non-source/non-dest server from acting as an interior node. They
        diverge on the second pass: level 1 relaxes the rule when one
        endpoint is a disconnected server (a server whose direct uplink to
        its rail/ToR is in the failed set), routing through that server's
        own HBI cluster peers; level 2 suppresses this fallback entirely,
        leaving such pairs as NaN.
    """
    failed = _normalize_failed(failed_edges)
    failed = _expand_cluster_cascades(topology, failed)
    adj = _build_adjacency(topology, failed)

    servers = sorted(topology.servers)
    server_set = set(servers)
    n = len(servers)
    idx = {s: i for i, s in enumerate(servers)}

    D: set[int] = set()
    peers: dict[int, set[int]] = {}
    if forbid_server_transit == 1 and failed:
        D = disconnected_servers(topology, failed)
        peers = peer_sets(topology, D)

    M = np.full((n, n), np.nan, dtype=float)
    np.fill_diagonal(M, 0.0)

    for src in servers:
        i = idx[src]
        # Pass 1: strict (or unrestricted if rule is off).
        strict_blocked = (server_set - {src}) if forbid_server_transit else set()
        dist = _bfs_with_blocked_transit(adj, src, strict_blocked)
        for s, d in dist.items():
            if s == src or s not in server_set:
                continue
            M[i, idx[s]] = d

    if not D:
        return M

    # Pass 2a: for each disconnected server S, BFS from S allowing transit
    # through S's own cluster peers. This fills (S, T) for any T that is not
    # itself disconnected (paths to other disconnected T need peers(T) too).
    for s in D:
        i = idx[s]
        blocked = server_set - {s} - peers[s]
        dist = _bfs_with_blocked_transit(adj, s, blocked)
        for t, d in dist.items():
            if t == s or t not in server_set or t in D:
                continue
            j = idx[t]
            if np.isnan(M[i, j]):
                M[i, j] = d
                M[j, i] = d

    # Pass 2b: both endpoints disconnected. Per-pair BFS with the union of
    # both peer sets allowed as transit. |D| is small in practice.
    for s, t in combinations(sorted(D), 2):
        i, j = idx[s], idx[t]
        if not np.isnan(M[i, j]):
            continue
        blocked = server_set - {s} - peers[s] - peers[t]
        dist = _bfs_with_blocked_transit(adj, s, blocked)
        d = dist.get(t)
        if d is not None:
            M[i, j] = d
            M[j, i] = d
    return M


def _bfs_with_blocked_transit(adj: dict[int, list[int]],
                              src: int,
                              blocked_transit: set[int]) -> dict[int, int]:
    """BFS from src; nodes in `blocked_transit` are reachable but not expanded."""
    dist: dict[int, int] = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        d_next = dist[u] + 1
        for v in adj[u]:
            if v in dist:
                continue
            dist[v] = d_next
            if v in blocked_transit:
                continue
            q.append(v)
    return dist
