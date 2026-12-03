"""Build the all-ECMP shortest-paths CSV for a topology.

Schema (one row per unordered server pair, src < dst):
    src:int, dst:int, length:int, paths:str
where `paths` is a JSON list of paths and each path is a JSON list of node ids.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import networkx as nx
import pandas as pd

from Topology_Gen.constructs import Topology

_CSV_DIR = Path(__file__).resolve().parent


def csv_path_for(topology: Topology, forbid_server_transit: bool = False) -> Path:
    suffix = "_nostransit" if forbid_server_transit else ""
    return _CSV_DIR / f"{topology.instance_key()}{suffix}.csv"


def build_csv(topology: Topology, out_path: str | os.PathLike | None = None,
              overwrite: bool = False, forbid_server_transit: bool = False) -> Path:
    """Enumerate all ECMP shortest paths between every server pair, write CSV.

    When `forbid_server_transit` is True, the strict-with-fallback rule applies:
    each pair is searched on `switches | {src, dst}` so no server appears as an
    interior node. The fallback (relaxing the rule through HBI clusters adjacent
    to a failed link) only fires under failures; `build_csv` is called without
    failures, so this entry point is effectively strict. Failure-time relaxation
    happens in `Shortest_Path.update.apply_failures`. When False (default), the
    full graph is used.
    """
    out = Path(out_path) if out_path else csv_path_for(topology, forbid_server_transit)
    if out.exists() and not overwrite:
        return out

    g = topology.graph
    servers = sorted(topology.servers)
    switches = set(topology.switches) if forbid_server_transit else None
    rows = []
    for i, src in enumerate(servers):
        if forbid_server_transit:
            for dst in servers[i + 1:]:
                sub = g.subgraph(switches | {src, dst})
                try:
                    length = nx.shortest_path_length(sub, src, dst)
                    paths = list(nx.all_shortest_paths(sub, src, dst))
                except nx.NetworkXNoPath:
                    rows.append((src, dst, -1, "[]"))
                    continue
                rows.append((src, dst, length, json.dumps(paths, separators=(",", ":"))))
        else:
            dist = nx.single_source_shortest_path_length(g, src)
            for dst in servers[i + 1:]:
                if dst not in dist:
                    rows.append((src, dst, -1, "[]"))
                    continue
                length = dist[dst]
                paths = list(nx.all_shortest_paths(g, src, dst))
                rows.append((src, dst, length, json.dumps(paths, separators=(",", ":"))))

    df = pd.DataFrame(rows, columns=["src", "dst", "length", "paths"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def load_csv(path: str | os.PathLike) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["paths"] = df["paths"].apply(json.loads)
    return df


def path_uses_edge(path: list[int], u: int, v: int) -> bool:
    """True iff consecutive (u,v) or (v,u) appears in path."""
    for a, b in zip(path, path[1:]):
        if (a == u and b == v) or (a == v and b == u):
            return True
    return False


def path_uses_any_edge(path: list[int], failed: Iterable[tuple[int, int]]) -> bool:
    failed_set = {frozenset(e) for e in failed}
    for a, b in zip(path, path[1:]):
        if frozenset((a, b)) in failed_set:
            return True
    return False
