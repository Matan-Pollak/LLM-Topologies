"""
Sensitivity of the traffic (dynamic) energy to the energy-per-bit value.
Run (from power_cost_energy/):   python dynamic_energy/run_energy_per_bit_cases.py   Outputs: outputs/dynamic_energy/
Needs the routing cache:  python -m common.route_workloads

Cases are listed in params.json -> traffic_energy.cases (name, J/bit per network hop, source).
Traffic energy is linear in the energy-per-bit value, so each case rescales the routed result;
static power, completion time and static energy are the same in every case.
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
ALL = [C.BASELINE] + TOPOS
CASES = P["traffic_energy"]["cases"]
E_MAIN = P["traffic_energy"]["energy_per_bit_per_network_hop_joule"]


def main():
    base = results.load(P)
    nw = base.workload.nunique()
    rows = []
    for case in CASES:
        e = case["joule_per_bit_per_network_hop"]
        df = base.copy()
        df["traffic_energy_j"] = df.traffic_energy_j * e / E_MAIN
        df["static_energy_j"] = df.static_power_w * df.get("delay_p100_s")
        df["total_energy_j"] = df.static_energy_j + df.traffic_energy_j
        routed = df[df.topology.isin(TOPOS)]
        best = routed.loc[routed.groupby("workload").total_energy_j.idxmin()].topology.value_counts()
        g = df.groupby("topology")
        for t in ALL:
            s = g.get_group(t)
            has_t = t in TOPOS                       # Rail-only has no routed completion time
            rows.append({
                "case": case["name"], "energy_per_bit_per_hop_j": e, "topology": t, "workloads": nw,
                "mean_traffic_energy_j": s.traffic_energy_j.mean(),
                "mean_static_energy_j": s.static_energy_j.mean() if has_t else np.nan,
                "mean_total_energy_j": s.total_energy_j.mean() if has_t else np.nan,
                "mean_traffic_share": (s.traffic_energy_j / s.total_energy_j).mean() if has_t else np.nan,
                "workloads_with_lowest_total_energy": int(best.get(t, 0)) if has_t else np.nan,
                "source": case["source"]})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "energy_per_bit_cases_summary.csv", index=False, float_format=PL.FMT)
    show = summ.drop(columns=["source", "workloads"])
    print(show.to_string(index=False, float_format=lambda x: f"{x:,.4g}"))

    # ------------------------------------------------ fig: stacked mean energy, one bar per case
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.8 / len(CASES)
    hatches = ["//", "xx", "..", "\\\\"]
    fig_rows = {"x": list(range(len(TOPOS))), "topology": TOPOS}
    top = 0.0
    for k, case in enumerate(CASES):
        s = summ[(summ.case == case["name"]) & summ.topology.isin(TOPOS)].set_index("topology").loc[TOPOS]
        x = np.arange(len(TOPOS)) + (k - (len(CASES) - 1) / 2) * w
        st, tr = s.mean_static_energy_j / 1e6, s.mean_traffic_energy_j / 1e6
        ax.bar(x, st, width=w * 0.92, color=[PL.COLORS[t] for t in TOPOS])
        ax.bar(x, tr, width=w * 0.92, bottom=st, color=[PL.COLORS[t] for t in TOPOS], alpha=0.45,
               hatch=hatches[k % len(hatches)], edgecolor="white",
               label=f"Traffic, {case['name']}: {case['joule_per_bit_per_network_hop'] * 1e12:.0f} pJ/bit/hop")
        for xi, t in zip(x, TOPOS):
            ax.text(xi, st[t] + tr[t], f"{st[t] + tr[t]:.2f}\n({s.mean_traffic_share[t]:.1%})",
                    ha="center", va="bottom", fontsize=7)
        top = max(top, (st + tr).max())
        key = PL.col(case["name"])
        fig_rows["mean_static_energy_j"] = s.mean_static_energy_j.to_numpy()
        fig_rows[f"mean_traffic_energy_j_{key}"] = s.mean_traffic_energy_j.to_numpy()
        fig_rows[f"mean_total_energy_j_{key}"] = s.mean_total_energy_j.to_numpy()
        fig_rows[f"mean_traffic_share_{key}"] = s.mean_traffic_share.to_numpy()
    ax.set_xticks(range(len(TOPOS))); ax.set_xticklabels(TOPOS); ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("Network energy per workload (MJ)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", title="Solid = static (same in every case)",
              title_fontsize=8)
    ax.grid(True, axis="y", ls="--", lw=0.4)
    ax.set_title(f"Mean over {nw} workloads, 1024 GPUs; labels: total MJ (traffic share)\n"
                 "HyperX dims per workload", fontsize=8)
    PL.save(fig, pd.DataFrame(fig_rows), OUT, "fig_energy_per_bit_cases")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
