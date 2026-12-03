"""
Route the 55 dense 1024-GPU workloads on the three topologies and cache the results
(used by the static power and dynamic energy scripts).

Run (from power_cost_energy/):   python -m common.route_workloads [--workers 8] [--limit N] [--force]
                                                                 [--engine fast|reference]

Engines
  fast (default) : common/fast_ecmp.py - same ECMP split as graph_overloading's router, seconds per
                   workload. Delay = paper Sec. 5.4 model averaged over the equal-cost paths.
  reference      : the graph_overloading functions themselves (slow at 1024 GPUs):
                     assign_and_plot.assign_od_to_edges_shortest(split_equal_shortest=True)
                     assign_and_plot.compute_gpu_to_gpu_delay_df(split_equal_shortest=False)
                   writes to outputs/cache/reference/.
Both use the analyzer's capacity rule: capacity = max(3.5e13, 1.5 * max edge load), chained
over the topologies of a workload in the analyzer's order.

Per workload, writes into outputs/cache/ (fast) or outputs/cache/reference/:
    loads/<Topology>__<workload>.npz   per directed link: u, v, load (bytes)   <- the ECMP link loads
    summary/<workload>.json            per topology: byte-hops, completion time, components
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths, graphs, counts as C  # noqa: E402

def dirs(engine: str):
    root = paths.CACHE_DIR if engine == "fast" else paths.CACHE_DIR / "reference"
    return root / "loads", root / "summary"


ORDER = ["Fat-tree", "HyperX", "Dragonfly+"]          # analyzer order (matters for the capacity chain)
PCTS = [50, 90, 95, 97, 99, 100]
_STATE: dict = {}


def _init():
    P = paths.load_params()
    n = P["simulation"]["world_size"]
    _STATE.update(P=P, n=n, ft=graphs.build_fat_tree(n, P), df=graphs.build_dragonfly(n, P))


def hop_matrix(G, n: int) -> np.ndarray:
    """GPU-to-GPU hop counts under the no-GPU-transit rule (assign_and_plot's BFS helper)."""
    from assign_and_plot import _single_source_shortest_path_length_no_gpu_transit as bfs
    D = np.zeros((n, n), dtype=np.int16)
    for s in range(n):
        d = bfs(G, s, num_endpoints=n)
        for t in range(n):
            D[s, t] = d.get(t, -1)
    return D


def phase_byte_hops(D: np.ndarray, od: np.ndarray) -> dict:
    """ECMP paths are all shortest => sum of link loads = sum_ij S_ij * hops_ij.
    1-hop pairs ride the HBI; every other pair uses network links only."""
    off = ~np.eye(D.shape[0], dtype=bool)
    hbi = (D == 1) & off
    net = (D >= 2)
    return {"bytes": float(od[off].sum()),
            "hbi_byte_hops": float(od[hbi].sum()),
            "network_byte_hops": float((od[net] * D[net]).sum())}


def process(name: str, force: bool = False, engine: str = "fast") -> str:
    from assign_and_plot import (annotate_graph_with_loads, assign_od_to_edges_shortest,
                                 compute_gpu_to_gpu_delay_df, get_edge_load_stats)
    from graph_overload_analyzer import load_csv_to_csr
    from common.fast_ecmp import Router

    LOAD_DIR, SUM_DIR = dirs(engine)
    fast = engine == "fast"
    out = SUM_DIR / f"{name}.json"
    if out.exists() and not force:
        return f"cached  {name}"
    t0 = time.time()
    P, n = _STATE["P"], _STATE["n"]
    dm = P["delay_model"]
    OD = load_csv_to_csr(paths.MATRICES_DIR / f"{name}.csv")
    od_dense = np.asarray(OD.todense(), dtype=np.float64)
    base = {"Fat-tree": _STATE["ft"], "HyperX": graphs.build_hyperx_for_workload(n, name),
            "Dragonfly+": _STATE["df"]}

    Gs, cap = {}, dm["min_capacity_bytes"]
    for topo in ORDER:
        if fast:
            G = base[topo]
            rt = Router(G, n)
            load, D = rt.route(od_dense)
            Gs[topo] = (G, rt, load, D)
            cap = max(cap, float(load.max()) * dm["capacity_headroom"])
        else:
            G = deepcopy(base[topo])
            el = assign_od_to_edges_shortest(G, OD, weight="weight", split_equal_shortest=True, num_endpoints=n)
            annotate_graph_with_loads(G, el, capacity=None)
            cap = max(cap, get_edge_load_stats(G)["max"] * dm["capacity_headroom"])
            Gs[topo] = (G, el)

    res = {"workload": name, "engine": engine, "capacity_bytes": cap, "topologies": {}}
    active = (od_dense > 0) & ~np.eye(n, dtype=bool)
    for topo in ORDER:
        if fast:
            G, rt, load, D = Gs[topo]
            u = np.array([e[0] for e in rt.edges], np.int32)
            v = np.array([e[1] for e in rt.edges], np.int32)
            rho = np.minimum(load / cap, 0.999999)
            delay = od_dense / dm["bandwidth_bytes_per_sec"] * rt.ecmp_mean_path_cost(1.0 / (1.0 - rho))
        else:
            G, el = Gs[topo]
            annotate_graph_with_loads(G, el, capacity=cap)
            u, v, load = zip(*[(a, b, d["load"]) for a, b, d in G.edges(data=True)])
            u, v, load = np.array(u, np.int32), np.array(v, np.int32), np.array(load, np.float64)
            delay = compute_gpu_to_gpu_delay_df(G, OD, num_endpoints=n, split_equal_shortest=False,
                                                bandwidth_bytes_per_sec=dm["bandwidth_bytes_per_sec"],
                                                alpha_per_hop_sec=0.0).to_numpy()
            D = hop_matrix(G, n)
        np.savez_compressed(LOAD_DIR / f"{topo}__{name}.npz", u=u, v=v, load=load, n=n, capacity=cap)
        is_hbi = (u < n) & (v < n)
        dv = delay[active]

        phases = {"Total": phase_byte_hops(D, od_dense)}
        for ph, d in paths.PHASE_DIRS.items():
            f = d / f"{name}_{ph.lower()}_only.csv"
            if f.exists():
                phases[ph] = phase_byte_hops(D, np.asarray(load_csv_to_csr(f).todense(), dtype=np.float64))

        comp = C.from_graph(G, n, topo)
        meta = G.graph.get("meta", {})
        res["topologies"][topo] = {
            "config": str(meta.get("params", {}).get("dims", meta.get("params", ""))),
            "switches": comp.switches, "ports_used": comp.ports_used,
            "ports_rounded": comp.ports("rounded", P), "max_radix_needed": comp.max_radix_needed,
            "links_gpu_sw": comp.links_gpu_sw, "links_sw_sw": comp.links_sw_sw,
            "transceivers": comp.transceivers(P),
            "network_byte_hops": float(load[~is_hbi].sum()),   # sum of ECMP loads on network links
            "hbi_byte_hops": float(load[is_hbi].sum()),
            "max_link_load": float(load.max()), "loaded_links": int((load > 0).sum()),
            "delay_pcts_s": {f"p{p}": float(np.percentile(dv, p)) for p in PCTS},
            "active_pairs": int(active.sum()),
            "phases": phases,
        }
    res["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return f"done    {name}  ({res['seconds']} s)"


def _job(args):
    return process(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--engine", choices=["fast", "reference"], default="fast")
    ap.add_argument("--only", default="", help="substring filter on workload names")
    a = ap.parse_args()
    for d in dirs(a.engine):
        d.mkdir(parents=True, exist_ok=True)
    names = paths.workload_names()
    if a.only:
        names = [x for x in names if a.only in x]
    if a.limit:
        names = names[:a.limit]
    print(f"{len(names)} workloads, {a.workers} workers", flush=True)
    if a.workers <= 1:
        _init()
        for nm in names:
            print(process(nm, a.force, a.engine), flush=True)
    else:
        with Pool(a.workers, initializer=_init) as pool:
            for msg in pool.imap_unordered(_job, [(nm, a.force, a.engine) for nm in names]):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
