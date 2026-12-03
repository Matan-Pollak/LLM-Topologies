"""
Static network power of the Table 1 instances + traffic energy from the ECMP link loads.
Run (from power_cost_energy/):   python static_power/run_static_power.py     Outputs: outputs/static_power/

  (A) static power = 18 W * ports + 9 W * transceivers            (Rail-only eq. 5), Table 1 instances
  (B) traffic energy = e_bit * 8 * sum(ECMP load on network links) [J per matrix window], 1024 GPUs,
      55 workloads. Needs the routing cache:  python -m common.route_workloads
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from common import paths, counts as C, results  # noqa: E402
from common import plotting as PL  # noqa: E402
from common.plotting import plt  # noqa: E402

P = paths.load_params()
OUT = paths.out_dir("static_power")
NS = P["table1"]["n_values"]
ALL = [C.BASELINE] + C.TOPOLOGIES
RO = P["rail_only_baseline"]


def part_a():
    rows = []
    for n in NS:
        base = C.table_instance(C.BASELINE, n, P)
        base1 = C.rail_only(n, RO["num_rails"], max_radix=10**9)
        for topo in ALL:
            c = C.table_instance(topo, n, P)
            w = C.static_power_w(c, P)
            rows.append({"topology": topo, "n": n, "config": c.config, "switches": c.switches,
                         "ports_used": c.ports_used, "transceivers": c.transceivers(P),
                         "static_power_w": w,
                         "static_power_rel_rail_only": w / C.static_power_w(base, P),
                         "static_power_w_rounded_radix": C.static_power_w(c, P, "rounded"),
                         "static_power_rel_rail_only_single_switch_rails": w / C.static_power_w(base1, P)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "static_power_table1_long.csv", index=False, float_format=PL.FMT)
    wa = df.pivot(index="topology", columns="n", values="static_power_w").loc[ALL]
    wr = df.pivot(index="topology", columns="n", values="static_power_rel_rail_only").loc[ALL]
    wv = df.pivot(index="topology", columns="n", values="static_power_rel_rail_only_single_switch_rails").loc[ALL]
    wa.to_csv(OUT / "static_power_table1_absolute_w.csv", float_format=PL.FMT)
    wr.to_csv(OUT / "static_power_table1_relative_to_rail_only.csv", float_format=PL.FMT)
    wv.to_csv(OUT / "static_power_table1_relative_to_rail_only_VARIANT_single_switch_rails.csv", float_format=PL.FMT)

    lines = ["% Static power rows for Table 1 (Rail-only eq. 5, 18 W/port, 9 W/transceiver,",
             "% used ports, 2 transceivers per network link). Columns: n = " + ", ".join(map(str, NS)), ""]
    for topo in ALL:
        a = " & ".join(f"{wa.loc[topo, n] / 1e3:.1f}" for n in NS)
        b = " & ".join(f"{wr.loc[topo, n]:.2f}" for n in NS)
        v = " & ".join(f"{wv.loc[topo, n]:.2f}" for n in NS)
        if topo == C.BASELINE:
            nr = P["rail_only_baseline"]["num_rails"]
            a1 = " & ".join(format(C.static_power_w(C.rail_only(n, nr, max_radix=10**9), P) / 1e3, ".1f") for n in NS)
            lines += ["% --- Rail-only baseline A: built from radix-128 switches (2-tier rails above 1024 GPUs)",
                      rf"Static power (kW) & {a} \\",
                      "% --- Rail-only baseline B: one switch per rail (no radix cap)",
                      rf"Static power (kW) & {a1} \\", ""]
            continue
        lines += [f"% --- {topo}", rf"Static power (kW) & {a} \\",
                  rf"Static power / Rail-only (radix-128 switches) & {b} \\",
                  rf"Static power / Rail-only (one switch per rail) & {v} \\", ""]
    (OUT / "table1_static_power_rows.tex").write_text("\n".join(lines), encoding="utf-8")
    print(wr.round(2).to_string())

    for suffix, w, what in (("", wr, f"Rail-only built from radix-{RO['max_radix']} switches"),
                            ("_VARIANT_single_switch_rails", wv, "VARIANT: Rail-only with one switch per rail")):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        data = pd.DataFrame({"n": NS})
        for topo in C.TOPOLOGIES:
            data[PL.col(topo)] = w.loc[topo, NS].to_numpy()
            ax.plot(NS, data[PL.col(topo)], color=PL.COLORS[topo], marker=PL.MARKERS[topo], lw=2, label=topo)
        ax.axhline(1, color=PL.COLORS["Rail-only"], ls="--", lw=1, label="Rail-only (= 1)")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels(NS)
        yt = [0.75, 1, 1.5, 2, 3, 5, 8, 12, 16]; ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}x" for v in yt]); ax.minorticks_off()
        ax.set_xlabel("Number of GPUs (Table 1 instances)"); ax.set_ylabel("Static network power relative to Rail-only")
        ax.grid(True, ls="--", lw=0.4); ax.legend(frameon=False); ax.set_title(what, fontsize=9)
        stem = "fig_static_power_vs_n" + suffix
        tex = "\n".join([r"\begin{tikzpicture}",
                         r"\begin{axis}[width=12cm, height=6.5cm, xmode=log, log basis x=2, ymode=log,",
                         r"  xtick={64,128,256,512,1024,2048,4096}, xticklabels={64,128,256,512,1024,2048,4096},",
                         r"  ytick={0.75,1,1.5,2,3,5,8,12,16}, yticklabels={0.75,1,1.5,2,3,5,8,12,16},",
                         r"  xlabel={Number of GPUs}, ylabel={Static network power relative to Rail-only},",
                         r"  grid=both, grid style={dashed, line width=0.25pt}, legend pos=north west, legend cell align=left]"]
                        + [rf"\addplot[{PL.TIKZ_COLORS[t]}, thick, mark={PL.TIKZ_MARKS[t]}] table[col sep=comma, x=n, y={PL.col(t)}] {{{stem}.csv}}; \addlegendentry{{{t}}}"
                           for t in C.TOPOLOGIES]
                        + [r"\addplot[mplgray, dashed, domain=64:4096] {1}; \addlegendentry{Rail-only}",
                           r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
        PL.save(fig, data, OUT, stem, tex)


def part_b():
    df = results.load(P)
    nw = df.workload.nunique()
    ro = df[df.topology == C.BASELINE].set_index("workload").traffic_energy_j
    df["traffic_energy_rel_rail_only"] = df.traffic_energy_j / df.workload.map(ro)
    cols = ["workload", "model", "tp", "pp", "dp", "topology", "config", "network_byte_hops",
            "traffic_energy_j", "traffic_energy_rel_rail_only"]
    df[cols].to_csv(OUT / "traffic_energy_per_workload_long.csv", index=False, float_format=PL.FMT)
    df.pivot(index="workload", columns="topology", values="traffic_energy_j")[ALL].to_csv(
        OUT / "traffic_energy_per_workload_joule.csv", float_format=PL.FMT)

    g = df.groupby("topology")
    summ = pd.DataFrame({"mean_j": g.traffic_energy_j.mean(), "min_j": g.traffic_energy_j.min(),
                         "max_j": g.traffic_energy_j.max(), "std_j": g.traffic_energy_j.std(),
                         "mean_rel_rail_only": g.traffic_energy_rel_rail_only.mean(),
                         "min_rel_rail_only": g.traffic_energy_rel_rail_only.min(),
                         "max_rel_rail_only": g.traffic_energy_rel_rail_only.max()}).loc[ALL]
    summ.insert(0, "workloads", nw)
    print(summ.round(3).to_string())

    e = P["traffic_energy"]["energy_per_bit_per_network_hop_joule"]
    # absolute energy spans 4 orders of magnitude across workloads (model size), so the figure
    # shows the per-workload ratio to Rail-only; absolute means are in the CSV and on the labels
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = range(len(ALL))
    m = summ.mean_rel_rail_only
    ax.bar(x, m, color=[PL.COLORS[t] for t in ALL], width=0.6)
    ax.errorbar(x, m, yerr=[m - summ.min_rel_rail_only, summ.max_rel_rail_only - m],
                fmt="none", ecolor="black", capsize=4, lw=1)
    for i, t in enumerate(ALL):
        ax.text(i, summ.max_rel_rail_only[t] + 0.03, f"{m[t]:.2f}x\n(mean {summ.mean_j[t] / 1e3:.0f} kJ)",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(ALL); ax.set_ylim(0, summ.max_rel_rail_only.max() * 1.25)
    ax.set_ylabel("Traffic energy relative to Rail-only")
    ax.set_title(f"Mean over {nw} workloads, 1024 GPUs; whiskers = min/max over workloads\n"
                 f"e_bit = {e:.3g} J/bit/hop (cancels in the ratio)", fontsize=8)
    ax.grid(True, axis="y", ls="--", lw=0.4)
    out = summ.reset_index()
    out.insert(0, "x", range(len(out)))
    out["err_minus_rel"] = out.mean_rel_rail_only - out.min_rel_rail_only
    out["err_plus_rel"] = out.max_rel_rail_only - out.mean_rel_rail_only
    tex = "\n".join([
        "% NOTE: " + results.SIM_NOTE,
        r"\begin{tikzpicture}",
        r"\begin{axis}[width=10cm, height=6.5cm, ybar, bar width=18pt, ymin=0,",
        r"  xtick=data, xticklabels from table={fig_traffic_energy_by_topology.csv}{topology},",
        r"  ylabel={Traffic energy relative to Rail-only}, ymajorgrids, grid style={dashed, line width=0.25pt}]",
        r"\addplot+[error bars/.cd, y dir=both, y explicit] table[col sep=comma, x=x, y=mean_rel_rail_only,",
        r"  y error minus=err_minus_rel, y error plus=err_plus_rel] {fig_traffic_energy_by_topology.csv};",
        r"\end{axis}", r"\end{tikzpicture}"]) + "\n"
    PL.save(fig, out, OUT, "fig_traffic_energy_by_topology", tex)


if __name__ == "__main__":
    part_a()
    part_b()
    print("done ->", OUT)
