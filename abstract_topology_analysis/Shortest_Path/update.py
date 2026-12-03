"""Incremental shortest-paths update after edge failures.

For each cached pair, drop any path that uses a failed edge. If at least one
path survives, the (src,dst) length is unchanged (the survivors are still
equal-cost shortest in the failed graph). Otherwise the pair is "dirty" and we
re-run BFS/all_shortest_paths against the failed graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import networkx as nx
import pandas as pd

from Topology_Gen.constructs import Topology

from .compute import load_csv, path_uses_any_edge
from .cluster_adjacency import disconnected_servers, peer_sets


def _normalize_failed(failed: Iterable[tuple[int, int]]) -> set[frozenset]:
    return {frozenset(e) for e in failed}


def _expand_cluster_cascades(topology: Topology,
                             failed: set[frozenset]) -> set[frozenset]:
    """Cascade intra-cluster server-server failures to the full K_8 mesh.

    HBI clusters share fate across their 28 server-server links: lose one,
    they all go. Server-to-rail / server-to-ToR edges are independent and
    are never added by this expansion.
    """
    nodes = topology.nodes
    triggered: set[int] = set()
    for fe in failed:
        a, b = tuple(fe)
        na, nb = nodes.get(a), nodes.get(b)
        if (na is not None and nb is not None
                and na.kind == "server" and nb.kind == "server"
                and na.meta_dict.get("cluster") == nb.meta_dict.get("cluster")):
            triggered.add(na.meta_dict["cluster"])
    if not triggered:
        return failed

    cluster_servers: dict[int, list[int]] = {}
    for nid, node in nodes.items():
        if node.kind == "server":
            cluster_servers.setdefault(node.meta_dict["cluster"], []).append(nid)

    expanded = set(failed)
    for c in triggered:
        members = cluster_servers.get(c, [])
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                expanded.add(frozenset((members[i], members[j])))
    return expanded


def apply_failures(csv_path: str | Path,
                   failed_edges: Iterable[tuple[int, int]],
                   topology: Topology,
                   forbid_server_transit: int = 0) -> pd.DataFrame:
    """Return an updated DataFrame reflecting the given edge failures.

    The topology is needed only when re-running BFS for dirty pairs; pass the
    same instance that was used to build the CSV. `forbid_server_transit` is
    a 3-level int: 0 (off, default), 1 (--noit), 2 (--maxnoit). Levels 1 and
    2 both share the strict subgraph `switches | {src, dst}` for dirty-pair
    recompute and both apply the intra-cluster cascade. They diverge on the
    disconnected-server fallback: under level 1, when the strict search
    yields no path AND `src` or `dst` is a server whose direct uplink to
    its rail/ToR is in the failed set, transit is relaxed for that pair
    through that disconnected server's own HBI cluster peers (and the
    other endpoint's peers, if it too is disconnected). Under level 2 the
    fallback is suppressed entirely — such pairs are reported as
    unreachable (length -1), modeling those servers as disconnected.
    """
    df = load_csv(csv_path)
    failed = _normalize_failed(failed_edges)
    failed = _expand_cluster_cascades(topology, failed)
    df.attrs["dirty_rows"] = 0
    df.attrs["untouched_rows"] = len(df)
    df.attrs["filtered_rows"] = 0
    if not failed:
        return df

    # Walk each cached pair. The optimization (note G): we only re-run BFS for
    # pairs where every stored shortest path uses at least one failed edge. If
    # any ECMP sibling survives, the recorded length is still correct.
    dirty_idx: list[int] = []
    filtered = 0
    untouched = 0
    for i, row in df.iterrows():
        if row["length"] < 0:
            continue
        original = row["paths"]
        kept = [p for p in original if not path_uses_any_edge(p, failed)]
        if len(kept) == len(original):
            untouched += 1
            continue
        df.at[i, "paths"] = kept
        if kept:
            filtered += 1
        else:
            dirty_idx.append(i)
    df.attrs["untouched_rows"] = untouched
    df.attrs["filtered_rows"] = filtered
    df.attrs["dirty_rows"] = len(dirty_idx)

    if not dirty_idx:
        return df

    # Build the failed graph once for recompute.
    g = topology.graph.copy()
    for fe in failed:
        a, b = tuple(fe)
        if g.has_edge(a, b):
            g.remove_edge(a, b)
    switches = set(topology.switches) if forbid_server_transit else None
    peers_by_server: dict[int, set[int]] = {}
    if forbid_server_transit == 1 and failed:
        peers_by_server = peer_sets(
            topology, disconnected_servers(topology, failed))

    for i in dirty_idx:
        src, dst = int(df.at[i, "src"]), int(df.at[i, "dst"])
        if forbid_server_transit:
            length, paths = _strict_with_fallback(
                g, src, dst, switches, peers_by_server)
        else:
            try:
                length = nx.shortest_path_length(g, src, dst)
                paths = list(nx.all_shortest_paths(g, src, dst))
            except nx.NetworkXNoPath:
                length, paths = -1, []
        df.at[i, "length"] = length
        df.at[i, "paths"] = paths

    return df


def _strict_with_fallback(g, src, dst, switches, peers_by_server):
    """Strict (switches+endpoints) first; on no-path, retry only when src or
    dst is a disconnected server, and only through that server's own HBI
    cluster peers (unioned with the peer set of the other endpoint if it
    too is disconnected).

    Returns (length, paths). Both -1/[] if no path is admissible.
    """
    strict_sub = g.subgraph(switches | {src, dst})
    try:
        length = nx.shortest_path_length(strict_sub, src, dst)
        return length, list(nx.all_shortest_paths(strict_sub, src, dst))
    except nx.NetworkXNoPath:
        pass
    allowed = peers_by_server.get(src, set()) | peers_by_server.get(dst, set())
    if not allowed:
        return -1, []
    relaxed_sub = g.subgraph(switches | {src, dst} | allowed)
    try:
        length = nx.shortest_path_length(relaxed_sub, src, dst)
        return length, list(nx.all_shortest_paths(relaxed_sub, src, dst))
    except nx.NetworkXNoPath:
        return -1, []
