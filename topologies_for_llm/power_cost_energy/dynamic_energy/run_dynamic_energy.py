"""
Traffic-dependent (dynamic) energy vs. static energy, per topology per workload.
Run (from power_cost_energy/):   python dynamic_energy/run_dynamic_energy.py    Outputs: outputs/dynamic_energy/
Needs the routing cache:  python -m common.route_workloads

Per (workload, topology), 1024 GPUs:
    E_static  = P_static * T            P_static = 18 W * ports + 9 W * transceivers of the routed graph
                                        T = completion time = largest GPU-pair delay (paper Sec. 5.4 model)
    E_traffic = e_bit * 8 * sum(ECMP load on network links)          (dynamic, traffic-dependent part)
    E_total   = E_static + E_traffic
Then averaged over the 55 workloads => one value per topology.

Rail-only is not included here: it has no routed delay (the ECMP router forbids the HBI
forwarding Rail-only relies on), so it has no completion time in this model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import paths, counts as C, results  # noqa: E402
from common import plotting as PL  # noqa: E402
from common.plotting import plt  # noqa: E402

P = paths.load_params()
OUT = paths.out_dir("dynamic_energy")
TOPOS = C.TOPOLOGIES
T_COL = "delay_p100_s"


def main():
    df = results.load(P)
    df = df[df.topology.isin(TOPOS)].copy()
    nw = df.workload.nunique()
    df["completion_time_s"] = df[T_COL]
    df["static_energy_j"] = df.static_power_w * df.completion_time_s
    df["total_energy_j"] = df.static_energy_j + df.traffic_energy_j
    df["traffic_share"] = df.traffic_energy_j / df.total_energy_j
    # HyperX also at the Table-1 instance's static power (4x4x8), for insertion next to Table 1
    n = P["simulation"]["world_size"]
    p_tab = {t: C.static_power_w(C.table_instance(t, n, P), P) for t in TOPOS}
    df["static_power_w_table_instance"] = df.topology.map(p_tab)
    df["static_energy_j_table_instance_power"] = df.static_power_w_table_instance * df.completion_time_s

    cols = ["workload", "model", "tp", "pp", "dp", "topology", "config", "ports_used", "transceivers",
            "static_power_w", "completion_time_s", "delay_p97_s", "delay_p99_s",
            "static_energy_j", "traffic_energy_j", "total_energy_j", "traffic_share",
            "static_power_w_table_instance", "static_energy_j_table_instance_power"]
    ph_cols = [c for c in df.columns if c.startswith("traffic_energy_") and c.endswith("_j") and c != "traffic_energy_j"]
    df[cols + ph_cols].to_csv(OUT / "energy_per_workload_long.csv", index=False, float_format=PL.FMT)
    for v in ("static_energy_j", "traffic_energy_j", "total_energy_j", "completion_time_s"):
        df.pivot(index="workload", columns="topology", values=v)[TOPOS].to_csv(
            OUT / f"per_workload_{v}.csv", float_format=PL.FMT)

    g = df.groupby("topology")
    summ = g[["static_power_w", "completion_time_s", "static_energy_j", "traffic_energy_j", "total_energy_j",
              "traffic_share", "static_energy_j_table_instance_power"] + ph_cols].mean().loc[TOPOS]
    summ.columns = ["mean_" + c for c in summ.columns]
    for v in ("static_energy_j", "traffic_energy_j", "total_energy_j"):
        summ[f"min_{v}"], summ[f"max_{v}"] = g[v].min(), g[v].max()
    summ["static_power_w_min"], summ["static_power_w_max"] = g.static_power_w.min(), g.static_power_w.max()
    # how often each topology has the lowest total energy
    best = df.loc[df.groupby("workload").total_energy_j.idxmin()].topology.value_counts()
    summ["workloads_with_lowest_total_energy"] = [int(best.get(t, 0)) for t in TOPOS]
    summ.insert(0, "workloads", nw)
    print(summ.T.to_string(float_format=lambda x: f"{x:,.4g}"))

    # ---------------------------------------------------------------- fig: stacked mean energy
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(TOPOS))
    st, tr = summ.mean_static_energy_j / 1e6, summ.mean_traffic_energy_j / 1e6
    ax.bar(x, st, width=0.6, color=[PL.COLORS[t] for t in TOPOS], label="Static: P_static x completion time")
    ax.bar(x, tr, width=0.6, bottom=st, color=[PL.COLORS[t] for t in TOPOS], alpha=0.45, hatch="//",
           edgecolor="white", label="Traffic: e_bit x bit-hops")
    for i, t in enumerate(TOPOS):
        ax.text(i, st[t] + tr[t], f"{st[t] + tr[t]:.2f} MJ\n({summ.mean_traffic_share[t]:.1%} traffic)",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(TOPOS); ax.set_ylabel("Network energy per workload (MJ)")
    ax.set_ylim(0, (st + tr).max() * 1.25)
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(True, axis="y", ls="--", lw=0.4)
    e = P["traffic_energy"]["energy_per_bit_per_network_hop_joule"]
    ax.set_title(f"Mean over {nw} workloads, 1024 GPUs. e_bit = {e:.3g} J/bit/hop\n"
                 "HyperX dims per workload", fontsize=8)
    out = summ.reset_index()[["topology", "mean_static_energy_j", "mean_traffic_energy_j", "mean_total_energy_j",
                              "mean_traffic_share", "mean_completion_time_s", "mean_static_power_w"]]
    out.insert(0, "x", range(len(out)))
    tex = "\n".join([
        "% NOTE: " + results.SIM_NOTE,
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=10cm, height=6.5cm, ybar stacked, bar width=18pt, ymin=0,",
        r"  xtick=data, xticklabels from table={fig_energy_static_vs_traffic.csv}{topology},",
        r"  ylabel={Network energy per workload (J)}, ymajorgrids, grid style={dashed, line width=0.25pt},",
        r"  legend pos=north west, legend cell align=left]",
        r"\addplot table[col sep=comma, x=x, y=mean_static_energy_j] {fig_energy_static_vs_traffic.csv}; \addlegendentry{Static}",
        r"\addplot table[col sep=comma, x=x, y=mean_traffic_energy_j] {fig_energy_static_vs_traffic.csv}; \addlegendentry{Traffic}",
        r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
    PL.save(fig, out, OUT, "fig_energy_static_vs_traffic", tex)

    # ---------------------------------------------------------------- fig: per-workload scatter
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for t in TOPOS:
        s = df[df.topology == t]
        ax.scatter(s.static_energy_j, s.traffic_energy_j, s=22, color=PL.COLORS[t], marker=PL.MARKERS[t],
                   alpha=0.75, label=t, edgecolor="none")
    lim = [min(df.traffic_energy_j.min(), df.static_energy_j.min()) / 2, max(df.static_energy_j.max(), df.traffic_energy_j.max()) * 2]
    ax.plot(lim, lim, color="gray", ls="--", lw=1, label="static = traffic")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Static energy  P_static x T  (J)"); ax.set_ylabel("Traffic energy  e_bit x bit-hops  (J)")
    ax.grid(True, ls="--", lw=0.4); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"One point per workload ({nw}) per topology, 1024 GPUs", fontsize=8)
    sc = df.pivot(index="workload", columns="topology", values=["static_energy_j", "traffic_energy_j"])
    sc.columns = [f"{PL.col(t)}_{'static' if v.startswith('static') else 'traffic'}_j" for v, t in sc.columns]
    PL.save(fig, sc.reset_index(), OUT, "fig_energy_scatter_per_workload")

    # ---------------------------------------------------------------- phase breakdown
    if ph_cols:
        ph = g[ph_cols].mean().loc[TOPOS]
        ph.columns = [c.replace("traffic_energy_", "").replace("_j", "") + "_mean_j" for c in ph.columns]
        ph["sum_of_phases_mean_j"] = ph.sum(axis=1)
        ph["total_matrix_mean_j"] = summ.mean_traffic_energy_j
        ph.to_csv(OUT / "traffic_energy_by_phase_mean.csv", float_format=PL.FMT)
        print(ph.to_string(float_format=lambda x: f"{x:,.4g}"))

    summ.to_csv(OUT / "energy_summary_by_topology.csv", float_format=PL.FMT)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
