"""
Section 6 (link failures): per-topology aggregates over every single-link failure unit, for the three
relay rules, written to a cache that s05c_sec6_render.py turns into Figs. 11-13 and Table 2 per rule, and that
s05d_sec6_total_pxn.py combines with the Fat-tree under total PXN into the paper's Section 6 figures.

Relay rules (the distance from GPU s to GPU t; HBI = the 8-GPU full mesh):
  noit      the paper's rule for Dragonfly+ and HyperX (abstract_topology_analysis --noit,
            forbid_server_transit=1): no GPU may relay,
            except that a GPU whose own rail/ToR link failed is reached through its HBI peers, both ways.
  pxn_noit  noit, plus sender-side PXN: any path may start with one HBI hop to a peer of s.
  pxn       pure sender-side PXN: strict no-relay (forbid_server_transit=2, --maxnoit) plus the one-hop
            sender-side relay; a GPU whose own uplink failed can send but is unreachable from outside its HBI.
  maxnoit   strict, no relay at all (forbid_server_transit=2); used only for Fig. 11.
The same rule is used with and without the failure, so every change is measured against the rule's baseline.

Implementation:
  noit / maxnoit matrices come from the Section 6 code itself, Heatmaps.fast_distance.distance_matrix_fast
  (levels 1 / 2), including its HBI shared-fate cascade (one failed HBI link fails all 28).
  PXN: d'(s,t) = min(d(s,t), 1 + min_{p in HBI(s), p != s} d(p,t)), with d the level-1 (pxn_noit) or
  level-2 (pxn) matrix; disabled for the GPUs of an HBI whose mesh failed.
Failure units: Heatmaps.plot._failure_units(topology, "all") (one unit per HBI cluster, every other edge).

Aggregates per rule:
  hist[k]   number of ordered GPU pairs (s != t) whose hop count changes by k, summed over units
            (the "unreachable" count is kept separately, not in any k bin)
  max/unr   (n = 128 only) element-wise max over units and "disconnected by some unit" mask (Figs. 11-12, Table 2)

Usage:  python -B s05a_sec6_compute.py <topology> <n> [n_procs]
        topology in {fat_tree, dragonfly_plus, hyperx}; n in {128, 1024}
Writes: outputs/cache/sec6/<topology>_n<n>.npz   (+ .log)
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib.instances import sec6_topology  # noqa: E402

from Heatmaps.fast_distance import distance_matrix_fast  # noqa: E402
from Heatmaps.plot import _failure_units  # noqa: E402

RULES = ("noit", "pxn_noit", "pxn", "maxnoit")
CACHE = P.CACHE / "sec6"
_T = _UNITS = _BASE = None
_N = 0


def build(topo_name: str, n: int):
    return sec6_topology(topo_name, n)


def relay(M: np.ndarray, blocked_clusters: set) -> np.ndarray:
    """Sender-side one-hop PXN on top of distance matrix M (NaN = unreachable)."""
    X = np.where(np.isnan(M), np.inf, M)
    out = X.copy()
    n = X.shape[0]
    for c in range(n // 8):
        if c in blocked_clusters:
            continue
        R = X[8 * c:8 * c + 8]
        order = np.argsort(R, axis=0, kind="stable")
        m1 = np.take_along_axis(R, order[0:1], 0)[0]
        m2 = np.take_along_axis(R, order[1:2], 0)[0]
        for k in range(8):
            other = np.where(order[0] == k, m2, m1)               # min over the 7 peers p != s
            out[8 * c + k] = np.minimum(out[8 * c + k], 1.0 + other)
    np.fill_diagonal(out, 0.0)
    return np.where(np.isinf(out), np.nan, out)


def matrices(edge, tag) -> dict:
    """Distance matrices of every rule for one failure unit (edge=None: no failure)."""
    failed = [] if edge is None else [edge]
    L2 = distance_matrix_fast(_T, failed, forbid_server_transit=2)
    L1 = distance_matrix_fast(_T, failed, forbid_server_transit=1) if tag == "s2t" else L2
    blocked = {edge[0] // 8} if tag == "intra" else set()
    return {"noit": L1, "pxn_noit": relay(L1, blocked), "pxn": relay(L2, blocked), "maxnoit": L2}


def _init(topo_name, n):
    global _T, _UNITS, _BASE, _N
    _N = n
    _T = build(topo_name, n)
    assert sorted(_T.servers) == list(range(n)), "server ids must be 0..n-1 (HBI c = ids 8c..8c+7)"
    for s in _T.servers:
        assert _T.nodes[s].meta_dict["cluster"] == s // 8
    e, t = _failure_units(_T, "all")
    _UNITS = list(zip(e, t))
    _BASE = matrices(None, None)


def _work(chunk):
    n = _N
    off = ~np.eye(n, dtype=bool)
    acc = {r: {"hist": {}, "unr": 0} for r in RULES}
    if n == 128:
        for r in RULES:
            acc[r]["max"] = np.zeros((n, n))
            acc[r]["unrmask"] = np.zeros((n, n), dtype=bool)
    for i in chunk:
        edge, tag = _UNITS[i]
        for r, M in matrices(edge, tag).items():
            d = (M - _BASE[r])[off]
            nan = np.isnan(d)
            acc[r]["unr"] += int(nan.sum())
            vals, cnts = np.unique(d[~nan].astype(int), return_counts=True)
            h = acc[r]["hist"]
            for v, c in zip(vals, cnts):
                h[int(v)] = h.get(int(v), 0) + int(c)
            if n == 128:
                acc[r]["unrmask"] |= np.isnan(M)
                np.maximum(acc[r]["max"], np.where(np.isnan(M), 0.0, M), out=acc[r]["max"])
    return acc


def main():
    topo_name, n = sys.argv[1], int(sys.argv[2])
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _init(topo_name, n)
    units = len(_UNITS)
    chunks = [list(range(i, min(i + 8, units))) for i in range(0, units, 8)]
    total = {r: {"hist": {}, "unr": 0} for r in RULES}
    if n == 128:
        for r in RULES:
            total[r]["max"] = np.zeros((n, n))
            total[r]["unrmask"] = np.zeros((n, n), dtype=bool)
    log = open(CACHE / f"{topo_name}_n{n}.log", "w", encoding="utf-8")
    with Pool(nproc, initializer=_init, initargs=(topo_name, n)) as pool:
        for k, acc in enumerate(pool.imap_unordered(_work, chunks), 1):
            for r in RULES:
                total[r]["unr"] += acc[r]["unr"]
                for v, c in acc[r]["hist"].items():
                    total[r]["hist"][v] = total[r]["hist"].get(v, 0) + c
                if n == 128:
                    total[r]["unrmask"] |= acc[r]["unrmask"]
                    np.maximum(total[r]["max"], acc[r]["max"], out=total[r]["max"])
            if k % 20 == 0 or k == len(chunks):
                log.write(f"{k}/{len(chunks)} chunks  {time.time() - t0:.0f}s\n"); log.flush()
    out = {"units": units, "n": n, "tags": np.array([t for _, t in _UNITS])}
    for r in RULES:
        keys = sorted(total[r]["hist"])
        out[f"{r}_hist_keys"] = np.array(keys, dtype=int)
        out[f"{r}_hist_counts"] = np.array([total[r]["hist"][k] for k in keys], dtype=np.int64)
        out[f"{r}_unreachable"] = total[r]["unr"]
        out[f"{r}_base"] = _BASE[r]
        if n == 128:
            m = total[r]["max"].copy()
            m[total[r]["unrmask"]] = np.nan
            out[f"{r}_max"] = m
    np.savez_compressed(CACHE / f"{topo_name}_n{n}.npz", **out)
    log.write(f"DONE {units} units in {time.time() - t0:.0f}s\n"); log.close()
    print(f"{topo_name} n={n}: {units} units, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
