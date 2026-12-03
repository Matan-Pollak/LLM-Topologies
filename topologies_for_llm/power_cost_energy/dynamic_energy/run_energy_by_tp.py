"""
Static vs. traffic energy broken down by tensor-parallel (TP) size.
Run (from power_cost_energy/):   python dynamic_energy/run_energy_by_tp.py     Outputs: outputs/dynamic_energy/
Needs the routing cache:  python -m common.route_workloads

Same quantities as fig_energy_static_vs_traffic (run_dynamic_energy.py), 1024 GPUs:
    E_static = P_static * T  (T = completion time, delay_p100_s),  E_traffic = e_bit * 8 * bit-hops.
Per topology, one stacked bar per TP size (mean over the workloads with that TP) plus one over all TPs.
Note: each TP group holds a different set of workloads (models, PP/DP), so compare topologies
WITHIN a TP group; absolute heights across TP groups reflect the workload mix, not TP alone.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import paths, counts as C, results  # noqa: E402
from common import plotting as PL  # noqa: E402
from common.plotting import plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

P = paths.load_params()
OUT = paths.out_dir("dynamic_energy")
TOPOS = C.TOPOLOGIES
T_COL = "delay_p100_s"
STEM = "fig_energy_static_vs_traffic_by_tp"


def shade(color, k, n):
    """k-th of n shades of a colour, light -> full; the 'All' bar (k = n-1) is the full colour."""
    f = 0.55 * (1 - k / (n - 1)) if n > 1 else 0.0
    return tuple(c + (1 - c) * f for c in to_rgb(color))


def main():
    df = results.load(P)
    df = df[df.topology.isin(TOPOS)].copy()
    df["completion_time_s"] = df[T_COL]
    df["static_energy_j"] = df.static_power_w * df.completion_time_s
    df["total_energy_j"] = df.static_energy_j + df.traffic_energy_j
    best = df.loc[df.groupby("workload").total_energy_j.idxmin()][["workload", "topology"]]
    best = best.merge(df[["workload", "tp"]].drop_duplicates(), on="workload")

    tps = sorted(df.tp.unique())
    groups = [(f"TP={t}", df.tp == t, best.tp == t) for t in tps] + [("All", df.tp > 0, best.tp > 0)]
    ng = len(groups)
    w, gap = 0.8 / ng, 1.0
    rows = []
    for i, topo in enumerate(TOPOS):
        for k, (label, m, mb) in enumerate(groups):
            s = df[m & (df.topology == topo)]
            rows.append({"x": i * gap + (k - (ng - 1) / 2) * w, "topology": topo, "group": label,
                         "workloads": s.workload.nunique(),
                         "mean_static_power_w": s.static_power_w.mean(),
                         "mean_completion_time_s": s.completion_time_s.mean(),
                         "mean_static_energy_j": s.static_energy_j.mean(),
                         "mean_traffic_energy_j": s.traffic_energy_j.mean(),
                         "mean_total_energy_j": s.total_energy_j.mean(),
                         "mean_traffic_share": (s.traffic_energy_j / s.total_energy_j).mean(),
                         "workloads_with_lowest_total_energy": int((best[mb].topology == topo).sum())})
    out = pd.DataFrame(rows)
    print(out.drop(columns="x").to_string(index=False, float_format=lambda v: f"{v:,.4g}"))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for _, r in out.iterrows():
        k = [g[0] for g in groups].index(r.group)
        c = shade(PL.COLORS[r.topology], k, ng)
        st, tr = r.mean_static_energy_j / 1e6, r.mean_traffic_energy_j / 1e6
        ax.bar(r.x, st, width=w * 0.92, color=c, edgecolor="black" if r.group == "All" else "none", lw=0.6)
        ax.bar(r.x, tr, width=w * 0.92, bottom=st, color=c, alpha=0.45, hatch="//", edgecolor="white")
        ax.text(r.x, st + tr, f"{st + tr:.2f}\n({r.mean_traffic_share:.1%})\nwins {r.workloads_with_lowest_total_energy}"
                f"/{r.workloads}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(out.x); ax.set_xticklabels(out.group, fontsize=7)
    for i, topo in enumerate(TOPOS):
        ax.text(i * gap, -0.09, topo, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, fontweight="bold", color=PL.COLORS[topo])
    ax.set_ylim(0, out.mean_total_energy_j.max() / 1e6 * 1.3)
    ax.set_ylabel("Network energy per workload (MJ)")
    ax.bar(np.nan, np.nan, color="lightgray", label="Static: P_static x completion time")
    ax.bar(np.nan, np.nan, color="lightgray", alpha=0.45, hatch="//", edgecolor="white", label="Traffic: e_bit x bit-hops")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(True, axis="y", ls="--", lw=0.4)
    e = P["traffic_energy"]["energy_per_bit_per_network_hop_joule"]
    ax.set_title(f"Mean per TP size, 1024 GPUs, e_bit = {e * 1e12:.0f} pJ/bit/hop. Labels: total MJ (traffic share), "
                 "workloads where lowest total energy\nTP groups hold different workloads: compare topologies "
                 "within a TP size. HyperX dims per workload", fontsize=8)

    tex = "\n".join([
        "% NOTE: " + results.SIM_NOTE,
        "% One stacked bar per (topology, TP group); x positions are in the CSV (groups centred at 0, 1, 2).",
        r"\begin{tikzpicture}",
        rf"\begin{{axis}}[width=14cm, height=6.5cm, ybar stacked, bar width={w * 0.92 * 14 / 3.2:.2f}cm, ymin=0,",
        r"  xtick={0,1,2}, xticklabels={" + ", ".join(TOPOS) + "},",
        r"  ylabel={Network energy per workload (J)}, ymajorgrids, grid style={dashed, line width=0.25pt},",
        r"  legend pos=north west, legend cell align=left]",
        rf"\addplot table[col sep=comma, x=x, y=mean_static_energy_j] {{{STEM}.csv}}; \addlegendentry{{Static}}",
        rf"\addplot table[col sep=comma, x=x, y=mean_traffic_energy_j] {{{STEM}.csv}}; \addlegendentry{{Traffic}}",
        r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
    PL.save(fig, out, OUT, STEM, tex)
    plot_grouped_by_tp(out, [g[0] for g in groups], e)
    print("done ->", OUT)


def plot_grouped_by_tp(out, labels, e):
    """Same numbers, other layout: one cluster per TP group, the three topologies side by side."""
    stem = STEM + "_grouped_by_tp"
    nt = len(TOPOS)
    w = 0.8 / nt
    d = out.drop(columns="x").copy()
    d["x"] = [labels.index(g) + (TOPOS.index(t) - (nt - 1) / 2) * w for g, t in zip(d.group, d.topology)]
    d = d.sort_values("x").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for _, r in d.iterrows():
        c = PL.COLORS[r.topology]
        st, tr = r.mean_static_energy_j / 1e6, r.mean_traffic_energy_j / 1e6
        ax.bar(r.x, st, width=w * 0.92, color=c)
        ax.bar(r.x, tr, width=w * 0.92, bottom=st, color=c, alpha=0.45, hatch="//", edgecolor="white")
        ax.text(r.x, st + tr, f"{st + tr:.2f}\n({r.mean_traffic_share:.1%})\nwins {r.workloads_with_lowest_total_energy}"
                f"/{r.workloads}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    for i in range(1, len(labels)):
        ax.axvline(i - 0.5, color="gray", lw=0.5)
    ax.set_ylim(0, d.mean_total_energy_j.max() / 1e6 * 1.3)
    ax.set_ylabel("Network energy per workload (MJ)")
    for t in TOPOS:
        ax.bar(np.nan, np.nan, color=PL.COLORS[t], label=t)
    ax.bar(np.nan, np.nan, color="lightgray", alpha=0.45, hatch="//", edgecolor="white", label="Traffic (hatched)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", title="Solid = static", title_fontsize=8)
    ax.grid(True, axis="y", ls="--", lw=0.4)
    ax.set_title(f"Mean per TP size, 1024 GPUs, e_bit = {e * 1e12:.0f} pJ/bit/hop. Labels: total MJ (traffic share), "
                 "workloads where lowest total energy\nTP groups hold different workloads: compare bars within a "
                 "cluster. HyperX dims per workload", fontsize=8)
    tex = "\n".join([
        "% NOTE: " + results.SIM_NOTE,
        "% One stacked bar per (TP group, topology); x positions are in the CSV (clusters centred at 0..3).",
        r"\begin{tikzpicture}",
        rf"\begin{{axis}}[width=14cm, height=6.5cm, ybar stacked, bar width={w * 0.92 * 14 / 4.2:.2f}cm, ymin=0,",
        r"  xtick={" + ",".join(map(str, range(len(labels)))) + r"}, xticklabels={" + ", ".join(labels) + "},",
        r"  ylabel={Network energy per workload (J)}, ymajorgrids, grid style={dashed, line width=0.25pt},",
        r"  legend pos=north west, legend cell align=left]",
        rf"\addplot table[col sep=comma, x=x, y=mean_static_energy_j] {{{stem}.csv}}; \addlegendentry{{Static}}",
        rf"\addplot table[col sep=comma, x=x, y=mean_traffic_energy_j] {{{stem}.csv}}; \addlegendentry{{Traffic}}",
        r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
    PL.save(fig, d[["x"] + [c for c in d.columns if c != "x"]], OUT, stem, tex)


if __name__ == "__main__":
    main()
