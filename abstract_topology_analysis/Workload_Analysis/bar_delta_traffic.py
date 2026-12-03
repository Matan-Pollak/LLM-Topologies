"""Per-workload bar charts: traffic-weighted % of bytes at each nonzero
delta-hop value, grouped across the three topologies.

For a (workload, topology):
    pct(d) = 100 * sum(T[i,j] where D[i,j]==d) / sum(T)   for d = 1, 2, ...

D = deltamaxfail matrix under forbid_server_transit=1.  delta=0 is dropped.

One PNG per workload, three bars per delta value (one per topology).
Mirrors the style of Figure 7 in the user's paper (Fat-tree blue,
Dragonfly+ red, HyperX tan).

Run from the project root:
    python -m Workload_Analysis.bar_delta_traffic
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Topology_Gen import get
from Topology_Gen.constructs import Topology
from Workload_Analysis.transport_hop_change import (
    WORKLOADS, TOPOLOGIES, TM_DIR, load_traffic, delta_max_matrix,
)

OUT_DIR = ROOT / "Workload_Analysis" / "bar_delta_traffic"

# Topology label + bar color (Figure 7 palette).
PLOT_STYLE = {
    "fat_tree_direct": ("Fat-tree",    "#5b8df0"),  # blue
    "dragonfly_plus":  ("Dragonfly+",  "#e15759"),  # red
    "hyperx":          ("HyperX",      "#c9b58a"),  # tan
}

# Order in the grouped chart (left to right within each delta group).
PLOT_ORDER = ["fat_tree_direct", "dragonfly_plus", "hyperx"]


def traffic_pct_by_delta(T: np.ndarray, D: np.ndarray) -> dict[int, float]:
    """For each integer delta value present in D, percentage of total traffic
    in T that lies on pairs with that delta. delta=0 is excluded."""
    total = T.sum()
    if total == 0:
        return {}
    out: dict[int, float] = {}
    finite_mask = ~np.isnan(D)
    finite_vals = D[finite_mask].astype(int)
    for d in np.unique(finite_vals):
        di = int(d)
        if di == 0:
            continue
        mask = (D == di)
        out[di] = 100.0 * T[mask].sum() / total
    return out


def plot_workload(workload: str,
                  per_topo: dict[str, dict[int, float]]) -> Path:
    """Grouped bar chart for one workload, three topologies."""
    all_deltas = sorted({d for series in per_topo.values() for d in series})
    if not all_deltas:
        raise ValueError(f"{workload}: no nonzero deltas")

    n_groups = len(all_deltas)
    n_topos = len(PLOT_ORDER)
    bar_w = 0.8 / n_topos
    x = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, topo_name in enumerate(PLOT_ORDER):
        label, color = PLOT_STYLE[topo_name]
        heights = [per_topo[topo_name].get(d, 0.0) for d in all_deltas]
        offset = (i - (n_topos - 1) / 2) * bar_w
        ax.bar(x + offset, heights, width=bar_w, label=label,
               color=color, edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in all_deltas])
    ax.set_xlabel("delta hop count")
    ax.set_ylabel("percentage of effective hop deltas (%)")
    ax.set_title(workload.replace("_matrix.csv", ""))
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.legend(frameon=True)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = workload.replace(".csv", "") + "_bar_delta_traffic_noit"
    out = OUT_DIR / (stem + ".png")
    fig.savefig(out, dpi=140)
    plt.close(fig)

    csv_out = OUT_DIR / (stem + ".csv")
    with csv_out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delta_hop"] + [PLOT_STYLE[t][0] for t in PLOT_ORDER])
        for d in all_deltas:
            w.writerow([d] + [round(per_topo[t].get(d, 0.0), 6)
                              for t in PLOT_ORDER])
    return out


def main() -> int:
    # Precompute D once per topology (reused across all workloads).
    delta_by_topo: dict[str, np.ndarray] = {}
    for topo_name, kw in TOPOLOGIES:
        topo: Topology = get(topo_name).from_params(**kw)
        assert sorted(topo.servers) == list(range(128)), \
            f"{topo_name}: server ids must be 0..127"
        D = delta_max_matrix(topo)
        delta_by_topo[topo_name] = D
        print(f"# {topo.instance_key()}: max delta = "
              f"{int(np.nanmax(D))}, pairs with delta>0 = {int(np.sum(D > 0))}")

    for wl in WORKLOADS:
        T = load_traffic(TM_DIR / wl)
        per_topo: dict[str, dict[int, float]] = {}
        for topo_name in PLOT_ORDER:
            per_topo[topo_name] = traffic_pct_by_delta(T, delta_by_topo[topo_name])
        out = plot_workload(wl, per_topo)
        summary = ", ".join(
            f"{PLOT_STYLE[t][0]}: " +
            " ".join(f"d{d}={per_topo[t][d]:.1f}%" for d in sorted(per_topo[t]))
            for t in PLOT_ORDER
        )
        print(f"{wl} -> {out.name}")
        print(f"    {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
