"""Traffic-weighted % of GPU pairs whose shortest-path hop count changes
under the worst-case single-edge failure (no-server-transit, level 1).

For each (workload, topology):
    pct = 100 * sum(T[i,j] for i,j where D[i,j] != 0) / sum(T)

T is the transportation matrix (bytes). D = maxfail_hop - nofail_hop, with
forbid_server_transit=1. The fast BFS path (`Heatmaps.fast_distance`) is
used instead of the CSV-based path in `Heatmaps.plot`, which is ~minutes
per topology at n=128.

Run from the project root:
    python -m Workload_Analysis.transport_hop_change
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from Topology_Gen import get
from Topology_Gen.constructs import Topology
from Heatmaps.fast_distance import distance_matrix_fast

TM_DIR = ROOT / "transportation_matrices"
OUT_DIR = ROOT / "Workload_Analysis" / "results"

WORKLOADS = [
    "G13B_SP_tp8_pp2_128gpu_matrix.csv",
    "G13B_tp8_pp4_128gpu_matrix.csv",
    "G175B_tp8_pp8_128gpu_matrix.csv",
    "L65B_tp8_pp4_128gpu_matrix.csv",
]

TOPOLOGIES: list[tuple[str, dict]] = [
    ("dragonfly_plus",  dict(g=4, a=4)),
    ("fat_tree_direct", dict(n=128, p=1)),
    ("hyperx",          dict(L=(4, 2, 2))),
]


def load_traffic(path: Path) -> np.ndarray:
    df = pd.read_csv(path, index_col=0)
    assert df.shape == (128, 128), f"{path.name}: expected 128x128, got {df.shape}"
    return df.to_numpy(dtype=np.float64)


def _failure_candidates(topo: Topology) -> list[tuple[int, int]]:
    """One representative edge per failure unit, matching `max_distance_matrix`
    in `Heatmaps.plot`. Intra-cluster (HBI K_8) edges share fate so only one
    representative is tested per cluster."""
    cands: list[tuple[int, int]] = []
    seen_clusters: set[int] = set()
    for e in topo.iter_edges():
        a, b = e.endpoints
        na, nb = topo.nodes[a], topo.nodes[b]
        if (na.kind == "server" and nb.kind == "server"
                and na.meta_dict["cluster"] == nb.meta_dict["cluster"]):
            c = na.meta_dict["cluster"]
            if c in seen_clusters:
                continue
            seen_clusters.add(c)
        cands.append((a, b))
    return cands


def delta_max_matrix(topo: Topology) -> np.ndarray:
    """Fast deltamaxfail with forbid_server_transit=1: 128x128, no NaN."""
    M_base = distance_matrix_fast(topo, (), forbid_server_transit=1)
    n = M_base.shape[0]
    M_max = np.zeros_like(M_base)
    unreachable = np.zeros_like(M_base, dtype=bool)
    for edge in _failure_candidates(topo):
        M_e = distance_matrix_fast(topo, [edge], forbid_server_transit=1)
        unreachable |= np.isnan(M_e)
        finite = np.where(np.isnan(M_e), 0.0, M_e)
        np.maximum(M_max, finite, out=M_max)
    M_max[unreachable] = np.nan
    D = M_max - M_base
    return D


def pct_changed(T: np.ndarray, D: np.ndarray) -> float:
    mask = D != 0
    return 100.0 * T[mask].sum() / T.sum()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    print(f"{'topology':35s}  {'workload':45s}  {'pct':>7s}")
    print("-" * 92)

    for topo_name, kw in TOPOLOGIES:
        t0 = time.perf_counter()
        topo = get(topo_name).from_params(**kw)
        servers_sorted = sorted(topo.servers)
        assert servers_sorted == list(range(128)), (
            f"{topo_name}: server ids must be 0..127, got "
            f"{servers_sorted[:3]}..{servers_sorted[-3:]}"
        )

        D = delta_max_matrix(topo)
        elapsed = time.perf_counter() - t0
        assert not np.isnan(D).any(), f"{topo_name}: unexpected NaN under noit=1"
        assert np.array_equal(D, D.T), f"{topo_name}: D not symmetric"

        n_changed = int(np.sum(D != 0))
        n_unchanged_off_diag = int(np.sum(D == 0)) - 128
        print(f"# {topo.instance_key()}: pairs with hop change = {n_changed}, "
              f"unchanged off-diag = {n_unchanged_off_diag}, "
              f"delta computed in {elapsed:.1f}s")

        for wl in WORKLOADS:
            T = load_traffic(TM_DIR / wl)
            pct = pct_changed(T, D)
            print(f"{topo.instance_key():35s}  {wl:45s}  {pct:6.2f}%")
            rows.append({
                "topology": topo.instance_key(),
                "workload": wl,
                "pct_traffic_with_hop_change": round(pct, 4),
            })

    out_csv = OUT_DIR / "transport_hop_change_noit.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
