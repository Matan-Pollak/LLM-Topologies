"""
Independent check of the two PXN rules in s05a_sec6_compute.py, by brute force at 128 GPUs.

For each sampled failure unit (every unit type: HBI mesh, GPU-uplink, switch-switch) and every ordered
GPU pair (s, t), a BFS on the failed graph (HBI cascade applied) with an explicit transit rule:
  pxn       intermediate nodes: switches, plus ONE HBI peer of s taken as the very first hop
  pxn_noit  as pxn, plus the noit fallback: if s's own uplink failed, s's HBI peers may relay;
            if t's own uplink failed, t's HBI peers may relay
compared with the engine's matrices (relay() on top of distance_matrix_fast levels 2 / 1).
Writes: outputs/cache/sec6/check_pxn_bruteforce.csv
"""
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s05a_sec6_compute as E  # noqa: E402
from Heatmaps.plot import _failure_units  # noqa: E402
from Shortest_Path.update import _expand_cluster_cascades, _normalize_failed  # noqa: E402
from Shortest_Path.cluster_adjacency import disconnected_servers  # noqa: E402


def brute(topo, edge, rule):
    n = len(topo.servers)
    failed = _expand_cluster_cascades(topo, _normalize_failed([edge]))
    adj = {v: [] for v in topo.nodes}
    for e in topo.edges:
        a, b = e.endpoints
        if frozenset((a, b)) not in failed:
            adj[a].append(b); adj[b].append(a)
    D = disconnected_servers(topo, failed) if rule == "pxn_noit" else set()
    peers = lambda s: {8 * (s // 8) + k for k in range(8)} - {s}
    M = np.full((n, n), np.nan); np.fill_diagonal(M, 0)
    for s in range(n):
        for t in range(n):
            if s == t:
                continue
            allowed = set()
            if s in D: allowed |= peers(s)
            if t in D: allowed |= peers(t)
            # state = (node, first_hop_relay_taken); BFS
            dist = {(s, False): 0}
            q = deque([(s, False)])
            best = None
            while q and best is None:
                u, used = q.popleft()
                for v in adj[u]:
                    if v == t:
                        best = dist[(u, used)] + 1; break
                    if v >= n:                                       # switch: always transit
                        st = (v, used)
                    elif v in allowed:                               # noit fallback relay
                        st = (v, used)
                    elif u == s and v in peers(s):                   # PXN: first hop only
                        st = (v, True)
                    else:
                        continue
                    if st not in dist:
                        dist[st] = dist[(u, used)] + 1; q.append(st)
            if best is not None:
                M[s, t] = best
    return M


rows = []
random.seed(0)
for name in ("fat_tree", "dragonfly_plus", "hyperx"):
    E._init(name, 128)
    units = list(zip(*_failure_units(E._T, "all")))
    by_tag = {}
    for u in units:
        by_tag.setdefault(u[1], []).append(u)
    sample = [None] + [random.choice(v) for v in by_tag.values() for _ in range(2)]
    for u in sample:
        mats = E.matrices(None, None) if u is None else E.matrices(*u)
        for rule in ("pxn", "pxn_noit"):
            # no failure: brute force with an edge that is not in the graph (equivalent to an empty failure)
            Mb = brute(E._T, (-1, -2) if u is None else u[0], rule)
            same = np.array_equal(np.nan_to_num(mats[rule], nan=-9), np.nan_to_num(Mb, nan=-9))
            rows.append({"topology": name, "unit": "none" if u is None else f"{u[1]} {u[0]}", "rule": rule,
                         "identical": same, "asymmetric_pairs": int(np.sum(np.nan_to_num(Mb, nan=-9) != np.nan_to_num(Mb.T, nan=-9)))})
df = pd.DataFrame(rows)
df.to_csv(E.CACHE / "check_pxn_bruteforce.csv", index=False)
print(df.to_string(index=False))
print("ALL IDENTICAL" if df.identical.all() else "MISMATCH")
