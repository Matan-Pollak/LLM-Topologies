"""
Fig. 7: effective hop counts at 1024 GPUs over the 55 workloads of Figs. 8-9.

Definition (paper §5.2: "counting hops between communicating GPU pairs (from the transport matrix)"):
  share(h) = #{(i, j): i != j, S_ij > 0, hops(i, j) = h}  /  #{(i, j): i != j, S_ij > 0},
  pooled over the 55 workloads.
hops(i, j) = shortest path with no GPU as a transit node, on the same graphs as Figs. 8-9:
  Fat-tree paperlib.instances.go_fat_tree(1024); Dragonfly+ topologies.dragonfly_plus.DragonflyPlus;
  HyperX topologies.hyperx.HyperX built per workload (its GPU mapping depends on the workload),
  distances by assign_and_plot._single_source_shortest_path_length_no_gpu_transit.
Also writes the share by bytes (sum of S_ij per hop count / total) as a side table.

Usage:  python -B s03_fig07.py [--replot]
Writes: outputs/work/fig07/  fig07_hops.csv (+ _by_bytes.csv, _per_workload.csv), fig07_hops.png, fig07_hops.tex
"""
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paperlib import paths as P  # noqa: E402
from paperlib import pgf  # noqa: E402
from paperlib.instances import go_fat_tree  # noqa: E402

from assign_and_plot import _single_source_shortest_path_length_no_gpu_transit as sssp  # noqa: E402
from topologies.dragonfly_plus import DragonflyPlus  # noqa: E402
from topologies.hyperx import HyperX  # noqa: E402

N = 1024
OUT = P.work_dir("fig07")
TOPOS = ["Fat-tree", "Dragonfly+", "HyperX"]


def hop_matrix(G) -> np.ndarray:
    H = np.zeros((N, N), dtype=np.int16)
    for s in range(N):
        d = sssp(G, s, num_endpoints=N)
        row = np.array([d.get(t, -1) for t in range(N)], dtype=np.int16)
        H[s] = row
    assert (H[~np.eye(N, dtype=bool)] > 0).all(), "a GPU pair is unreachable without GPU transit"
    return H


def main():
    if "--replot" in sys.argv:                      # redraw from the saved CSV, no recomputation
        share = pd.read_csv(OUT / "fig07_hops.csv")
        return draw(share)
    fixed = {"Fat-tree": hop_matrix(go_fat_tree(N)),
             "Dragonfly+": hop_matrix(DragonflyPlus(num_nodes=N, router_ports=256, gpus_per_leaf=8,
                                                     inter_group_variant="medium", link_capacity=1.0,
                                                     link_weight=1.0).convert_to_networkx())}
    pairs = {t: defaultdict(int) for t in TOPOS}
    byts = {t: defaultdict(float) for t in TOPOS}
    per_wl = []
    off = ~np.eye(N, dtype=bool)
    for w in P.workloads():
        csv = P.MATRICES / f"{w}.csv"
        S = pd.read_csv(csv, index_col=0).to_numpy(float)
        m = (S > 0) & off
        hx = hop_matrix(HyperX(num_nodes=N, router_ports=256, endpoints_per_router=8, aggregate_tp_groups=False,
                               transport_csv_path=str(csv), link_capacity=1.0, link_weight=1.0).convert_to_networkx())
        for t, H in (("Fat-tree", fixed["Fat-tree"]), ("Dragonfly+", fixed["Dragonfly+"]), ("HyperX", hx)):
            hv, sv = H[m], S[m]
            rec = {"workload": w, "topology": t, "pairs": int(m.sum())}
            for h in np.unique(hv):
                c = int((hv == h).sum())
                pairs[t][int(h)] += c
                byts[t][int(h)] += float(sv[hv == h].sum())
                rec[f"h{int(h)}"] = c / m.sum()
            per_wl.append(rec)
    hops = sorted({h for t in TOPOS for h in pairs[t]})
    share = pd.DataFrame({"hops": hops, **{t: [100 * pairs[t].get(h, 0) / sum(pairs[t].values()) for h in hops] for t in TOPOS}})
    share_b = pd.DataFrame({"hops": hops, **{t: [100 * byts[t].get(h, 0) / sum(byts[t].values()) for h in hops] for t in TOPOS}})
    share.to_csv(OUT / "fig07_hops.csv", index=False, float_format="%.10g")
    share_b.to_csv(OUT / "fig07_hops_by_bytes.csv", index=False, float_format="%.10g")
    pd.DataFrame(per_wl).fillna(0).to_csv(OUT / "fig07_hops_per_workload.csv", index=False, float_format="%.10g")
    draw(share)


def draw(share):
    hops = list(share["hops"])
    # PNG
    x = np.arange(len(hops)); w = 0.8 / 3
    colors = {"Fat-tree": "#1f77b4", "Dragonfly+": "#d62728", "HyperX": "#a0785a"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, t in enumerate(TOPOS):
        ax.bar(x + (i - 1) * w, share[t], w, label=t, color=colors[t], alpha=0.55, edgecolor=colors[t])
    ax.set_xticks(x); ax.set_xticklabels([str(h) for h in hops])
    ax.set_xlabel("number of hops"); ax.set_ylabel("percentage of communicating GPU pairs (%)")
    ax.set_title("Effective hop counts, 1024 GPUs")
    ax.grid(axis="y", ls=":", lw=0.5); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig07_hops.png", dpi=200); plt.close(fig)

    # TikZ (x as text categories so every hop count gets its own slot)
    share_t = share.copy(); share_t["hops"] = share_t["hops"].astype(str)
    share_t.to_csv(OUT / "fig07_hops.csv", index=False, float_format="%.10g")
    tex = pgf.header("Fig. 7 - effective hop counts, 1024 GPUs, 55 workloads, pooled share of communicating\n"
                     "GPU pairs (S_ij > 0) per hop count. By bytes: fig07_hops_by_bytes.csv.")
    tex += pgf.grouped_bar("Plots/fig07_hops.csv", "hops", list(share_t["hops"]),
                           [(t, t, pgf.FIG13_STYLE[t]) for t in TOPOS], xlabel="number of hops",
                           ylabel="percentage of GPU pairs (\\%)", width="8cm", height="5cm")
    (OUT / "fig07_hops.tex").write_text(tex, encoding="utf-8")
    print(share.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
